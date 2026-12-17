"""YOLO crops -> experimental 3D identity; shop artwork follows a separate path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from .catalog import COPILOT, OUTPUT, read
from vision.piece_pipeline.common import PROJECT, sha256, write_json, write_csv
from vision.recognize_shop import _features, _similarity, load_templates
from .shop_index import match_artwork


def shop_regions(size):
    if size == (1920, 1092):
        return [(542 + 210 * i, 910, 205, 170, 121) for i in range(5)]
    if size == (1920, 1080):
        return [(492 + 236 * i, 875, 229, 194, 141) for i in range(5)]
    return []


def recognize_shop(image, db, index_path=OUTPUT / 'shop_features.npz'):
    regions = shop_regions(image.size)
    if not regions:
        return dict(status='unsupported_resolution', results=[], reason='No validated shop geometry for this resolution')
    templates = load_templates()
    valid_ids = {x['hero_id'] for x in db['heroes']}
    rows = []
    for i, (x, y, w, h, art_h) in enumerate(regions):
        rgb, edge = _features(image.crop((x + 6, y + 5, x + w - 4, y + 5 + art_h)))
        ranked = sorted([(_similarity(rgb, edge, t), t) for t in templates if t.champion_id in valid_ids],
                        key=lambda pair: pair[0], reverse=True)
        score, hero = ranked[0]
        margin = score - ranked[1][0]
        artwork = image.crop((x + 6, y + 5, x + w - 4, y + 5 + art_h))
        geometry = match_artwork(artwork, db, index_path)
        # Geometric matches survive UI scaling/cropping that degrades pixel NCC.
        # An NCC candidate alone is retained as diagnostics, never auto-accepted.
        accepted = geometry['accepted']
        reason = geometry['reason']
        rows.append(dict(slot_index=i, xyxy=[x, y, x + w, y + h], hero_id=geometry['hero_id'],
            hero_name=geometry['hero_name'], accepted=accepted, similarity=round(score, 6),
            margin=round(margin, 6), identity_confidence=None, reason=reason,
            confidence_semantics='NCC_similarity_not_calibrated_probability', identity_origin='model_prediction',
            candidate=dict(hero_id=hero.champion_id, name=hero.name), is_pseudo_label=True,
            geometric_match=geometry))
    strong = {x['hero_id'] for x in rows if x['accepted'] and x['geometric_match']['inliers'] >= 12}
    return dict(status='ok', results=rows, thresholds=dict(min_inliers=8, ratio=.45, min_coverage=.025, runner_margin=4),
        geometry='fixed_' + 'x'.join(map(str, image.size)), season_evidence='multiple_shop_artworks' if len(strong) >= 2 else 'insufficient',
        actual_game_patch_verified=False, configured_version=db['version'])


def choose_board_identity(variants, mapping, threshold=.88, margin_threshold=.20):
    tops = [v['top3'][0] for v in variants]
    if not tops:
        return dict(hero_name='unknown', hero_id=None, identity_confidence=None, reason='no_prediction')
    score = min(x['score'] for x in tops)
    api = tops[0]['api_name']
    margins = [v['top3'][0]['score'] - v['top3'][1]['score'] for v in variants]
    entry = mapping.get(api, {})
    if api == 'empty':
        reason = 'empty_or_domain_mismatch'
    elif len({x['api_name'] for x in tops}) != 1:
        reason = 'anchor_disagreement'
    elif score < threshold:
        reason = 'low_identity_score'
    elif min(margins) < margin_threshold:
        reason = 'ambiguous_identity'
    elif not entry.get('usable'):
        reason = 'unresolved_resource_mapping'
    elif api in {'DA_18_KhaZix', 'DA_18_Lux_Moonbeam'}:
        reason = 'upstream_known_confusion'
    else:
        reason = 'experimental_match'
    accepted = reason == 'experimental_match'
    return dict(hero_name=entry['name'] if accepted else 'unknown', hero_id=entry['hero_id'] if accepted else None,
        identity_confidence=score, confidence_semantics='uncalibrated_softmax_not_probability_of_correctness',
        identity_status='experimental_prediction' if accepted else 'unknown', reason=reason,
        api_name=api if accepted else None, candidate_api_name=api, candidate_name=entry.get('name'),
        anchor_variants=variants, identity_origin='external_model_prediction', is_pseudo_label=True,
        mapping_basis=entry.get('basis'), domain_status='pc_to_jcc_mobile_transfer_not_accuracy_validated')


def find_onnx_python():
    override = os.environ.get('GOLDEN_ONNX_PYTHON')
    candidates = [Path(override)] if override else []
    candidates += [COPILOT / '.venv/Scripts/python.exe', COPILOT / '.venv-gpu/Scripts/python.exe']
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # No implicit installation or downloads.
    return None


def recognize_board(source, records, db, require_season_evidence=True, shop=None):
    fallback = [dict(id=r['id'], hero_name='unknown', hero_id=None, identity_confidence=None,
        reason='no_compatible_board_model', identity_status='unknown', is_pseudo_label=True) for r in records]
    if require_season_evidence and (shop or {}).get('season_evidence') != 'multiple_shop_artworks':
        for row in fallback:
            row['reason'] = 'insufficient_season_evidence'
        return dict(status='rejected', records=fallback, elapsed_seconds=0)
    model = db['board_model']
    runtime = find_onnx_python()
    if not runtime or not Path(model['path']).is_file():
        return dict(status='unavailable', records=fallback, elapsed_seconds=0)
    if sha256(model['path']) != model['sha256'] or sha256(model['meta']) != model['meta_sha256']:
        raise ValueError('Board model or class metadata changed; rebuild and review the source mapping')
    request = dict(image=str(source), records=records, weights=model['path'], meta=model['meta'])
    started = time.perf_counter()
    done = subprocess.run([str(runtime), str(Path(__file__).with_name('board_worker.py'))],
        input=json.dumps(request, ensure_ascii=True), capture_output=True, text=True, encoding='utf-8', timeout=120,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
    if done.returncode:
        raise RuntimeError('ONNX worker failed: ' + done.stderr[-1800:])
    raw = json.loads(done.stdout)
    mapping = {x['api_name']: x for x in db['board_class_mapping']}
    results = []
    for row in raw['records']:
        results.append(dict(id=row['id'], **choose_board_identity(row['variants'], mapping)))
    return dict(status='experimental', records=results, elapsed_seconds=time.perf_counter() - started,
                inference_seconds=raw['elapsed_seconds'], provider=raw['provider'], model_sha256=model['sha256'],
                preprocessing='YOLO_body_height_scaled_context_180x205_gaussian_anchor_3_offsets',
                limitation='PC-to-mobile transfer is uncalibrated; no independent labeled mobile identity test set')


def annotate_run(data, database=OUTPUT / 'hero_database.json'):
    """Only annotate a newly created detection run; historical runs are never rewritten."""
    started = time.perf_counter()
    database = Path(database)
    out = Path(data['directory'])
    if (out / 'identity.json').exists():
        raise FileExistsError('Identity results already exist; create a fresh detection run')
    db = read(database)
    if sha256(PROJECT / 'vision/shop_manifest.json') != db['sources']['manifest_sha256']:
        raise ValueError('Shop catalog changed; rebuild the identity database')
    for hero in db['heroes']:
        if sha256(hero['reference_image']) != hero['image_sha256']:
            raise ValueError('Reference artwork changed; rebuild the identity database')
    source = out / 'source.png'
    with Image.open(source) as im:
        image = im.convert('RGB')
    feature_index = database.parent / 'shop_features.npz'
    if read(feature_index.with_suffix('.json'))['database_sha256'] != sha256(database):
        raise ValueError('Shop index belongs to a different database; rebuild the feature index')
    shop = recognize_shop(image, db, feature_index)
    try:
        board = recognize_board(source, data['records'], db, shop=shop)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        board = dict(status='error', error=str(error), records=[dict(id=r['id'], hero_name='unknown', hero_id=None,
            identity_confidence=None, identity_status='unknown', reason='identity_runtime_error') for r in data['records']])
    by_id = {r['id']: r for r in board['records']}
    for row in data['records']:
        row.update(by_id[row['id']])
    for slot in shop['results']:
        name = f"shop/slot_{slot['slot_index'] + 1}.png"
        (out / 'shop').mkdir(exist_ok=True)
        image.crop(slot['xyxy']).save(out / name)
        slot['crop'] = name
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19) if Path('C:/Windows/Fonts/msyh.ttc').exists() else ImageFont.load_default()
    for row in data['records']:
        color = '#51e4b0' if row.get('hero_id') else '#ffc46d'
        draw.rectangle(row['xyxy'], outline=color, width=3)
        x, y = row['xyxy'][:2]
        label = f"#{row['number']} {row['hero_name']}"
        if row.get('identity_confidence') is not None:
            label += f" · {row['identity_confidence']:.2f}*"
        y = max(0, y - 27)
        draw.rectangle(draw.textbbox((x, y), label, font=font), fill='#0c1929')
        draw.text((x, y), label, font=font, fill=color)
    for slot in shop['results']:
        x, y, _, _ = slot['xyxy']
        draw.rectangle(slot['xyxy'], outline='#80b9ff', width=2)
        label = f"商店 {slot['slot_index']+1} {slot['hero_name']}"
        draw.rectangle(draw.textbbox((x, max(0, y-25)), label, font=font), fill='#0c1929')
        draw.text((x, max(0, y-25)), label, font=font, fill='#80b9ff')
    preview.save(out / 'identity_preview.jpg', quality=94)
    result = dict(schema_version=1, version=db['version'], shop=shop, board=board,
        database_sha256=sha256(database), elapsed_seconds=time.perf_counter() - started,
        human_identity_labeling_required=False, training_data_exported=False,
        source_game_patch_verified=False, prediction_policy='Never promote model predictions to training truth')
    data['automatic_identity'] = result
    data['hero_classifier'] = db['board_model']['path'] if board['status'] == 'experimental' else None
    data['identity_note'] = 'Automatic shop matching + experimental 3D model. Scores are not calibrated accuracy probabilities.'
    write_json(out / 'identity.json', result)
    write_json(out / 'detections.json', data)
    write_csv(out / 'detections.csv', data['records'])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('--output', type=Path, default=OUTPUT / 'detections')
    p.add_argument('--device', default='cpu')
    p.add_argument('--database', type=Path, default=OUTPUT / 'hero_database.json')
    a = p.parse_args()
    from vision.piece_pipeline.detect import run_detection
    begin = time.perf_counter()
    data = annotate_run(run_detection(a.image, a.output, device=a.device), a.database)
    print(json.dumps(dict(directory=data['directory'], count=data['count'],
        named=sum(bool(r.get('hero_id')) for r in data['records']), elapsed_seconds=time.perf_counter()-begin), ensure_ascii=False))


if __name__ == '__main__':
    main()
