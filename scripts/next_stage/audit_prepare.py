"""Read-only utilization audit; copy only existing verified releases to a new candidate."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/yolo_audit'))
from audit_dataset import check_label
from vision.piece_pipeline.common import (DEFAULT_OUTPUT, IMAGE_EXT, capture_group, find_runs,
                                          read_json, sha256, write_csv, write_json)
from PIL import Image
import numpy as np
import yaml


def inventory(workspace, output):
    skip = {'.git', 'node_modules', '__pycache__', '.venv', 'venv', '.venv-gpu',
            'site-packages', 'pedestrian-tracking-system', 'TFT-Copilot-Test'}
    files = []
    for directory, dirs, names in os.walk(workspace):
        here = Path(directory)
        dirs[:] = [n for n in dirs if n not in skip and not (here / n).resolve().is_relative_to(output)]
        if here.is_relative_to(output):
            continue
        for name in names:
            p = here / name
            files.append(p)
    return files


def image_info(path):
    try:
        with Image.open(path) as im:
            im.load()
            size = list(im.size)
        return dict(image=str(path), sha256=sha256(path), size=size, error='')
    except Exception as e:
        return dict(image=str(path), sha256=None, size=None, error=str(e))


def label_path(image):
    parts = list(image.parts)
    if 'images' in parts:
        parts[parts.index('images')] = 'labels'
        return Path(*parts).with_suffix('.txt')
    if image.parent.name == 'selected_images':
        return image.parent.parent / 'labels' / (image.stem + '.txt')
    return image.with_suffix('.txt')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', type=Path, default=ROOT.parent)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--prepare', action='store_true')
    a = p.parse_args()
    workspace, out = a.workspace.resolve(), a.output.resolve()
    audit = out / 'audit'
    audit.mkdir(parents=True, exist_ok=True)
    files = inventory(workspace, out)
    raw = [f for f in files if f.suffix.lower() in IMAGE_EXT and re.fullmatch(r'frames(?:_\d+)?', f.parent.name)
           and 'VideoRecords' in f.parts]
    if not raw:
        raise RuntimeError('No raw frame directory found; inspect inventory before continuing.')
    runs = find_runs(workspace)
    if len(runs) < 2:
        raise RuntimeError('Two completed training runs with accessible datasets are required.')
    previous, current = runs[-2:]
    manifest_path = Path(current['dataset']) / 'manifest.csv'
    with manifest_path.open(encoding='utf-8-sig', newline='') as f:
        manifest = list(csv.DictReader(f))
    release = manifest_path.parents[2]
    # Only immutable published manifests with traceable historical approval are eligible.
    event_hashes = set()
    ledger_checks = []
    for ledger in release.rglob('events*.jsonl'):
        previous_hash, seq = '0' * 64, 0
        for line in ledger.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                event = json.loads(line)
                body = {k: v for k, v in event.items() if k != 'event_hash'}
                canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
                assert hashlib.sha256(canonical).hexdigest() == event['event_hash'], str(ledger)
                assert event['seq'] == seq + 1 and event['previous_hash'] == previous_hash, str(ledger)
                previous_hash, seq = event['event_hash'], event['seq']
                if event.get('origin') == 'explicit_human_review_ui' and event.get('outcome') == 'approved' and event.get('full_image_confirmed'):
                    event_hashes.add(event.get('event_hash'))
        ledger_checks.append(dict(path=str(ledger), events=seq, hash_chain_valid=True, last_event_hash=previous_hash))
    write_json(audit / 'approval_ledger_verification.json', ledger_checks)
    assert event_hashes, 'Missing human approval provenance'
    paired_images = [f for f in files if f.suffix.lower() in IMAGE_EXT and
                     ('images' in f.parts or f.parent.name == 'selected_images') and label_path(f).is_file()]
    other_raw = [f for f in files if f.suffix.lower() in IMAGE_EXT and f.is_relative_to(ROOT / 'data/raw')]
    sources = sorted(set(raw + other_raw + paired_images + [Path(r['image']) for r in manifest]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        infos = list(pool.map(image_info, sources))
    bypath = {r['image']: r for r in infos}
    byhash = defaultdict(list)
    for r in infos:
        if r['sha256']:
            byhash[r['sha256']].append(r)
    write_csv(audit / 'image_integrity.csv', infos)
    evidence = {str(f): sha256(f) for f in files if f.suffix.lower() == '.pt' or
                (f.suffix.lower() == '.txt' and 'labels' in f.parts) or f.name in {'args.yaml', 'data.yaml', 'annotations.json', 'events.jsonl'}}
    for f in raw + other_raw:
        evidence[str(f)] = bypath[str(f)]['sha256']
    write_json(audit / 'original_fingerprints.json', evidence)
    weight_rows = [dict(path=str(f), sha256=evidence[str(f)], bytes=f.stat().st_size) for f in files if f.suffix.lower() == '.pt']
    write_json(audit / 'historical_weights.json', weight_rows)
    write_csv(audit / '其他原始截图待审.csv', [dict(source_image=str(f), image_sha256=bypath[str(f)]['sha256'],
        category='需要人工审核', size=bypath[str(f)]['size'], error=bypath[str(f)]['error'],
        reason='项目data/raw下既有截图，单列于VideoRecords视频帧口径之外；未发现经批准的棋盘YOLO整图标签，未并入训练。') for f in other_raw])
    trained = {}
    checked_manifest = []
    for r in manifest:
        image, label = Path(r['image']), Path(r['label'])
        chk = check_label(label)
        assert r['human_approved'] == 'True' and r['approval_event_hash'] in event_hashes, r['id']
        assert bypath[str(image)]['sha256'] == r['image_sha256'] and sha256(label) == r['label_sha256'], r['id']
        assert not chk['errors'] and not chk['empty'] and len(chk['valid_rows']) == int(r['objects']), r['id']
        assert all(b[0] == 0 for b in chk['valid_rows']), r['id']
        trained[r['image_sha256']] = r
        checked_manifest.append({**r, 'approval_event_found': True, 'current_hashes_match': True})
    write_csv(audit / 'verified_historical_manifest.csv', checked_manifest)
    annotation_refs = defaultdict(list)
    ann_files = []
    for f in files:
        if f.name != 'annotations.json' or f.stat().st_size > 50_000_000:
            continue
        try:
            obj = read_json(f)
        except (ValueError, OSError):
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get('images'), list):
            continue
        ann_files.append(dict(path=str(f), images=len(obj['images']), classes=obj.get('class_names')))
        for r in obj['images']:
            digest = r.get('source_sha256') or r.get('source_hash')
            source = Path(r.get('source_image') or f.parent / 'source_images' / r.get('file', ''))
            if not digest and source.is_file():
                digest = sha256(source)
            if not digest:
                # Strict group + frame fallback; never join frame_00001 across captures.
                group = r.get('capture') or capture_group(source if source.is_file() else f)
                frame = re.search(r'(frame_\d+)', r.get('file', ''))
                candidates = [q for q in raw if capture_group(q) == group and frame and q.stem.endswith(frame[1])]
                if len(candidates) == 1:
                    digest = bypath[str(candidates[0])]['sha256']
            if digest:
                annotation_refs[digest].append(dict(path=str(f), status=r.get('status'),
                    boxes=len(r.get('boxes', [])), review_regions=r.get('review_regions', []),
                    human_approved_claim=r.get('human_approved', False), notes=r.get('notes', '')))
    labels_byhash = defaultdict(list)
    label_rows, orphan_labels = [], []
    label_versions = defaultdict(lambda: defaultdict(list))
    paired_labels = set()
    for image in paired_images:
        lp = label_path(image)
        paired_labels.add(lp)
        chk = check_label(lp)
        errors = chk['errors'] + (['nonzero_detection_class'] if any(b[0] != 0 for b in chk['valid_rows']) else [])
        row = dict(image=str(image), label=str(lp), sha256=bypath[str(image)]['sha256'], objects=len(chk['valid_rows']),
                   empty=chk['empty'], errors=errors, warnings=chk['warnings'])
        label_rows.append(row)
        if row['sha256']:
            labels_byhash[row['sha256']].append(row)
            normalized = tuple(sorted(tuple(b) for b in chk['valid_rows']))
            label_versions[row['sha256']][str(normalized)].append(str(lp))
    for f in files:
        if f.suffix.lower() == '.txt' and 'labels' in f.parts and f not in paired_labels:
            orphan_labels.append(str(f))
    write_csv(audit / 'all_yolo_pairs.csv', label_rows)
    write_json(audit / 'label_version_conflicts.json', [dict(image_sha256=k, versions=list(v.values()))
               for k, v in label_versions.items() if len(v) > 1])
    prediction_labels = [f for f in orphan_labels if '预测' in f or 'prediction' in f.lower()]
    write_json(audit / 'orphan_labels.json', dict(model_prediction_labels=prediction_labels,
        unresolved_annotation_labels=[f for f in orphan_labels if f not in prediction_labels],
        explanation='Ultralytics prediction labels live beside rendered predictions, not under images/. These are not missing training image-label pairs or human ground truth.'))
    write_json(audit / 'annotation_inventory.json', ann_files)
    archive_rows = []
    for f in files:
        if f.suffix.lower() != '.zip' or ('VideoRecords' not in f.parts and not f.is_relative_to(ROOT)):
            continue
        try:
            with zipfile.ZipFile(f) as z:
                names = z.namelist()
                archive_rows.append(dict(path=str(f), images=sum(Path(n).suffix.lower() in IMAGE_EXT for n in names),
                    cvat_xml=[n for n in names if n.lower().endswith('.xml')],
                    labels=sum(n.endswith('.txt') and 'labels/' in n.replace('\\', '/') for n in names),
                    annotations=[n for n in names if n.endswith('annotations.json')]))
        except zipfile.BadZipFile as e:
            archive_rows.append(dict(path=str(f), error=str(e)))
    write_json(audit / 'archives_cvat_inventory.json', dict(archives=archive_rows, xml_files=[str(f) for f in files if f.suffix.lower() == '.xml']))
    config_checks = []
    for f in files:
        if f.suffix.lower() not in {'.yaml', '.yml'}:
            continue
        try:
            cfg = yaml.safe_load(f.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError, yaml.YAMLError):
            continue
        if not isinstance(cfg, dict) or 'names' not in cfg or not all(isinstance(cfg.get(k), (str, list)) for k in ('train', 'val')):
            continue
        base = Path(cfg.get('path') or f.parent)
        if not base.is_absolute():
            base = f.parent / base
        checks = {}
        for split in ('train', 'val'):
            members = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
            checks[split] = [dict(path=str(base / member), exists=(base / member).exists()) for member in members]
        config_checks.append(dict(config=str(f), root=str(base), split_paths=checks,
            missing_paths=[v['path'] for c in checks.values() for v in c if not v['exists']], names=cfg['names'],
            relative_path_note='Relative path fields were resolved against the YAML folder for this static check; actual two training configs independently verified.'))
    write_json(audit / 'dataset_config_paths.json', config_checks)
    held = {}
    supplemental = release / 'supplemental_image_acceptance.csv'
    if supplemental.is_file():
        with supplemental.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                if r['eligible'] == 'False':
                    held[r['id']] = r['reason'] + ' ' + r.get('written_instructions', '')
    base_eligibility = release / 'provenance/base/eligibility.json'
    if base_eligibility.is_file():
        for r in read_json(base_eligibility)['records']:
            if not r['eligible']:
                held[r['id']] = json.dumps(r, ensure_ascii=False)
    selections = {}
    for f in files:
        if re.fullmatch(r'all_\d+_frame_selection.json', f.name):
            for r in read_json(f):
                if r.get('source_sha256'):
                    selections[r['source_sha256']] = r
    raw_hashes = defaultdict(list)
    for f in raw:
        raw_hashes[bypath[str(f)]['sha256']].append(f)
    rows = []
    for f in sorted(raw):
        info = bypath[str(f)]
        digest = info['sha256']
        refs, labs = annotation_refs[digest], labels_byhash[digest]
        group = capture_group(f)
        ident = group + '_' + f.stem
        mr = trained.get(digest)
        structurally_valid = any(not x['errors'] and not x['empty'] for x in labs)
        # Prefer published sources, then latest source annotations (not superseded revisions).
        newest = sorted(refs, key=lambda x: ('revision_history' not in x['path'], 'feedback_revision' not in x['path'],
                        'delivery_v2' in x['path'], 'annotation_run_20261103' in x['path']), reverse=True)
        primary = newest[0] if newest else None
        selected = selections.get(digest)
        partial = bool(primary and primary['review_regions'])
        category, reason, state = '需要人工审核', '没有完整可追溯的人工整图框批准；未加入训练。', '未发现标签'
        if refs or labs:
            state = '局部标注待修订' if partial else '已有参考标注待验收'
        if mr:
            category, reason, state = '可直接使用', '已发布人工验收标签，字节哈希、类别、框和批准事件核验通过。', '已确认完整标注'
        elif ident in held:
            category, reason, state = '需要修改', held[ident], '人工隔离待修订'
        elif partial:
            category, reason = '需要修改', '存在未解决review_regions；局部框不得作为完整真值。'
        elif labs and not structurally_valid:
            category, reason = '需要修改', '仅发现空标签或格式/类别异常标签。'
        elif selected and not selected.get('selected'):
            category, reason = '不建议使用', '历史逐帧筛选原因：' + selected.get('reason', '')
        if info['error']:
            category, reason = '不建议使用', '图片无法解码：' + info['error']
        elif digest and f != sorted(raw_hashes[digest])[0]:
            category, reason = '不建议使用', '完全重复副本；保留一个代表，原图不删除。'
        rows.append(dict(id=ident, capture=group, match_id=None, source_image=str(f), image_sha256=digest,
                         category=category, annotation_state=state, reason=reason, structurally_valid_reference=structurally_valid,
                         in_training=bool(mr and mr['split'] == 'train'), in_dev_validation=bool(mr and mr['split'] == 'val'),
                         reference_objects=mr['objects'] if mr else (primary['boxes'] if primary else max([x['objects'] for x in labs], default=0)),
                         annotation_files=sorted({x['path'] for x in refs}), label_files=[x['label'] for x in labs]))
    # Include any published sample absent from the actual raw folders, transparently.
    for digest, mr in trained.items():
        if digest not in raw_hashes:
            rows.append(dict(id=mr['id'], capture=mr['capture'], match_id=None, source_image=mr['source_image'], image_sha256=digest,
                category='可直接使用', annotation_state='已确认完整标注', reason='原始frames目录未找到同哈希，已发布副本存在且核验通过。',
                structurally_valid_reference=True, in_training=mr['split'] == 'train', in_dev_validation=mr['split'] == 'val',
                reference_objects=mr['objects'], annotation_files=[], label_files=[mr['label']]))
    write_csv(audit / 'all_source_images.csv', rows)
    for name in ['可直接使用', '需要修改', '需要人工审核', '不建议使用']:
        write_csv(audit / (name + '.csv'), [r for r in rows if r['category'] == name], list(rows[0]))
    unused = [r for r in rows if not r['in_training'] and not r['in_dev_validation'] and r['structurally_valid_reference']]
    write_csv(audit / '已有合格格式标签但未入集.csv', unused, list(rows[0]))
    verified_unused = [r for r in unused if r['category'] == '可直接使用']
    write_csv(audit / '已核实可新增训练.csv', verified_unused, list(rows[0]))
    # Historical similarity outputs are read as evidence, never reinterpreted as annotation approval.
    sim = read_json(release / 'similarity_report.json') if (release / 'similarity_report.json').is_file() else {}
    similarity_files = [str(f) for f in files if 'similar' in f.name.lower() and f.suffix.lower() in {'.csv', '.json'}]
    write_json(audit / 'similarity_evidence.json', dict(release_report=sim, files=similarity_files,
        limitation='capture is a video-source proxy; different capture folders do not prove different matches.'))
    # Cheap independent cross-split visual check on board/bench ROI; all 121*30 pairs.
    feature = {}
    for mr in manifest:
        with Image.open(mr['image']) as im:
            w, h = im.size
            roi = im.convert('L').crop((int(w * .22), int(h * .16), int(w * .8), int(h * .79))).resize((96, 96))
            feature[mr['id']] = np.asarray(roi, dtype=float) / 255
    near = []
    maximum = -1
    for tr in [r for r in manifest if r['split'] == 'train']:
        for vr in [r for r in manifest if r['split'] == 'val']:
            aa, bb = feature[tr['id']], feature[vr['id']]
            ma, mb = aa.mean(), bb.mean()
            cov = ((aa - ma) * (bb - mb)).mean()
            score = float((2 * ma * mb + .0001) * (2 * cov + .0009) /
                          ((ma * ma + mb * mb + .0001) * (aa.var() + bb.var() + .0009)))
            maximum = max(maximum, score)
            if score >= .9:
                near.append(dict(train=tr['id'], val=vr['id'], global_roi_ssim=score))
    write_json(audit / 'fresh_similarity_check.json', dict(method='global grayscale board+bench ROI SSIM, 96x96; heuristic only',
        pairs=current['train_images'] * current['val_images'], threshold=.9, maximum=maximum, high_similarity=near))
    catalog = read_json(ROOT / 'vision/shop_manifest.json')
    champs = read_json(ROOT / 'data/processed/s18_18_4/champions.json')
    cm = {str(c['id']): c['name'] for c in champs}
    catalog_audit = dict(source='vision/shop_manifest.json', season=catalog.get('season'), version=catalog.get('version'),
        entries=len(catalog['champions']), unique_ids=len({c['id'] for c in catalog['champions']}),
        missing_templates=[c['id'] for c in catalog['champions'] if not (ROOT / 'vision' / c['template']).is_file()],
        conflicting_processed_names=[dict(id=c['id'], manifest=c['name'], processed=cm[c['id']]) for c in catalog['champions'] if c['id'] in cm and c['name'] != cm[c['id']]],
        provenance='Existing versioned third-party shop-artwork metadata. Not independently authenticated game ground truth.',
        board_crop_identity_labels_confirmed=0, can_train_board_identity_classifier=False,
        limitation='Shop artwork and 3D board crops are different domains. Catalog names are suggestions for human review only; no appearance-to-identity mapping is inferred.')
    write_json(audit / 'identity_catalog_audit.json', catalog_audit)
    raw_counts = Counter(capture_group(f) for f in raw)
    unique_rows = {r['image_sha256']: r for r in rows if r['image_sha256']}
    summary = dict(raw_physical_images=len(raw), raw_unique_hashes=len(raw_hashes), raw_capture_counts=dict(raw_counts),
        other_project_raw_screenshots=len(other_raw), other_project_raw_list='audit/其他原始截图待审.csv',
        raw_corrupt_images=sum(bool(bypath[str(f)]['error']) for f in raw), audit_source_rows=len(rows),
        categories=dict(Counter(r['category'] for r in rows)), annotation_states=dict(Counter(r['annotation_state'] for r in rows)),
        unique_annotation_states=dict(Counter(r['annotation_state'] for r in unique_rows.values())),
        labeled_unique_raw_images=len({bypath[str(f)]['sha256'] for f in raw if annotation_refs[bypath[str(f)]['sha256']] or labels_byhash[bypath[str(f)]['sha256']]}),
        images_with_valid_reference_not_used=len(unused), verified_new_trainable_images=len(verified_unused),
        physical_yolo_pairs=len(label_rows), invalid_yolo_pairs=sum(bool(r['errors']) for r in label_rows),
        warning_yolo_pairs=sum(bool(r['warnings']) for r in label_rows), model_prediction_label_files=len(prediction_labels),
        orphan_annotation_labels=len(orphan_labels) - len(prediction_labels),
        annotation_files=len(ann_files), weight_files=len(weight_rows), runs=runs,
        known_fragmented_entity='capture5_frame_00218: one Ornn split into three boxes; held, never auto-merged.',
        independent_test_available=False, training_started=False,
        approved_identity_crops=0, source_files_modified=False)
    write_json(audit / 'summary.json', summary)
    # A reviewable delta is always written before any new dataset copies are made.
    plan = dict(action='copy verified historical split unchanged', source_dataset=current['dataset'],
        destination=str(out / 'third_training_candidate'), preserved_train=current['train_images'], preserved_val=current['val_images'],
        added_images=verified_unused, removed_images=[], modified_labels=[], training_started=False,
        limitation='No new approved images; this is a reproducible third-run preparation baseline, not an expanded dataset.')
    write_json(out / 'third_training_plan.json', plan)
    if a.prepare:
        prepare_candidate(out, manifest, current, previous, bool(near))
    print(json.dumps({k: v for k, v in summary.items() if k != 'runs'}, ensure_ascii=True, indent=2))


def prepare_candidate(out, manifest, current, previous, high_similarity):
    dest = out / 'third_training_candidate'
    if dest.exists():
        raise FileExistsError('Refusing to overwrite candidate dataset: ' + str(dest))
    rows = []
    for r in manifest:
        im, lp = Path(r['image']), Path(r['label'])
        ti, tl = dest / 'images' / r['split'] / im.name, dest / 'labels' / r['split'] / lp.name
        ti.parent.mkdir(parents=True, exist_ok=True)
        tl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(im, ti)
        shutil.copy2(lp, tl)
        assert sha256(ti) == r['image_sha256'] and sha256(tl) == r['label_sha256']
        rows.append({**r, 'image': str(ti), 'label': str(tl), 'copied_from_image': str(im), 'copied_from_label': str(lp)})
    train_hashes = {r['image_sha256'] for r in rows if r['split'] == 'train'}
    val_hashes = {r['image_sha256'] for r in rows if r['split'] == 'val'}
    assert not train_hashes & val_hashes
    old_val = {sha256(p) for p in map(Path, previous['members']['val'])}
    assert val_hashes == old_val, 'Historical 30-image development validation changed'
    groups = {s: {r['capture'] for r in rows if r['split'] == s} for s in ('train', 'val')}
    assert not groups['train'] & groups['val']
    write_csv(dest / 'manifest.csv', rows)
    data = dict(path=dest.as_posix(), train='images/train', val='images/val', names={0: 'chess_piece'}, nc=1)
    (dest / 'data.yaml').write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    cfg = yaml.safe_load(Path(current['args']).read_text(encoding='utf-8-sig'))
    # Fresh COCO initialization reproduces previous fair validation policy.
    config = {k: cfg[k] for k in ['model', 'epochs', 'patience', 'batch', 'imgsz', 'optimizer', 'lr0', 'seed', 'amp', 'workers', 'device']}
    assert Path(config['model']).is_file(), 'Official pretrained initialization is missing'
    config.update(data=(dest / 'data.yaml').as_posix(), project=(out / 'future_training_runs').as_posix(),
                  name='yolov8n_third_candidate', exist_ok=False, cache=False)
    (dest / 'train_config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    write_json(dest / 'PREPARATION_STATUS.json', dict(status='PREPARED_NOT_TRAINED_NO_NEW_APPROVALS',
        train_images=len(train_hashes), val_images=len(val_hashes), new_images=0, training_started=False,
        original_val_hashes_equal=True, train_val_exact_overlap=0, capture_groups={k: sorted(v) for k, v in groups.items()},
        heuristic_similarity_passed=not high_similarity, independent_test=False,
        limitation='Do not describe this as data expansion. Capture groups are not verified match IDs.'))


if __name__ == '__main__':
    main()
