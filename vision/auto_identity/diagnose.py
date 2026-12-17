"""Export saved identity inputs and strict shop text evidence without changing labels.

Run with the existing ONNX Python; --shop-ocr uses its bundled RapidOCR models.
The report never accepts a board identity or exports classification training data.
"""
import argparse
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .catalog import OUTPUT, read
from vision.piece_pipeline.common import sha256, write_json


def audit_mapping(db, meta, upstream):
    """Check metadata agreement, not the visual correctness of the upstream model."""
    source = {x['apiName']: x for x in upstream}
    heroes = {x['hero_id']: x for x in db['heroes']}
    aliases = {'DA_18_EliseSpider': '伊莉丝', 'DA_18_GnarBig': '纳尔',
               'DA_NidaleeCougar18_AD': '奈德丽'}
    rows, seen = [], set()
    for entry in db['board_class_mapping']:
        api = entry['api_name']
        problems = []
        if api in seen:
            problems.append('duplicate_api_name')
        seen.add(api)
        if api not in meta['classes']:
            problems.append('not_in_model_classes')
        if entry['usable']:
            hero = heroes.get(entry['hero_id'])
            expected = source.get(api, {}).get('name') or aliases.get(api)
            if not hero or hero['name'] != entry['name'] or expected != entry['name']:
                problems.append('name_or_id_mismatch')
            if hero and api not in hero['compatible_api_names'] and api not in aliases:
                problems.append('api_resource_mismatch')
            if hero and api in source and int(hero['cost']) != int(source[api]['cost']):
                problems.append('cost_mismatch')
        rows.append(dict(api_name=api, name=entry['name'], usable=entry['usable'], problems=problems))
    missing = sorted(set(meta['classes']) - seen)
    return dict(class_count=len(meta['classes']), resolved=sum(r['usable'] for r in rows),
                unresolved=sum(not r['usable'] for r in rows), missing_classes=missing,
                inconsistencies=sum(bool(r['problems']) for r in rows), rows=rows,
                limitation='Metadata agreement does not verify visual identity or mobile compatibility')


def decide_shop_evidence(readings, artwork, heroes, threshold=.90):
    """Require two exact OCR readings, a unique resource ID and artwork agreement."""
    texts = [str(r['text']).strip() for r in readings]
    result = dict(accepted=False, hero_name='unknown', hero_id=None, readings=readings,
                  identity_origin='automatic_shop_text_evidence', is_pseudo_label=True,
                  board_identity_inferred=False)
    if len(readings) < 2 or not texts[0] or len(set(texts)) != 1:
        result['reason'] = 'text_views_disagree_or_missing'
    elif any(float(r['score']) < threshold for r in readings):
        result['reason'] = 'low_text_score'
    else:
        matches = [h for h in heroes if h['name'] == texts[0]]
        if len(matches) != 1:
            result['reason'] = 'unknown_or_ambiguous_exact_name'
        elif not artwork.get('accepted') or artwork.get('hero_id') != matches[0]['hero_id']:
            result['reason'] = 'text_artwork_disagreement'
        else:
            result.update(accepted=True, hero_name=texts[0], hero_id=matches[0]['hero_id'],
                          reason='exact_text_and_artwork_agree')
    return result


def shop_text_evidence(image, slots, heroes, target):
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    recognizer = getattr(engine, 'text_rec', None)
    if recognizer is None:
        recognizer = engine.text_recognizer
    rows = []
    for slot in slots:
        x1, y1, x2, y2 = slot['xyxy']
        box = [x1 + 6, max(y1, y2 - 45), max(x1 + 7, x2 - 55), y2 - 9]
        crop = image.crop(box)
        name = f"shop_name_{slot['slot_index'] + 1}.png"
        crop.save(target / name)
        bgr = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        variants = [cv2.resize(bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                    cv2.cvtColor(cv2.resize(gray, None, fx=3, fy=3,
                                           interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)]
        predictions, _ = recognizer(variants)
        readings = [dict(text=str(r[0]), score=float(r[1])) for r in predictions]
        rows.append(dict(slot_index=slot['slot_index'], crop=name, xyxy=box,
                         **decide_shop_evidence(readings, slot, heroes)))
    return dict(status='ok', rows=rows, accepted=sum(r['accepted'] for r in rows),
                thresholds=dict(min_text_score=.90, exact_name_only=True),
                limitation='Two views use the same OCR model; agreement is not an accuracy measurement')


def export_diagnostics(run_directory, output=None, database=OUTPUT / 'hero_database.json', shop_ocr=False):
    run_directory = Path(run_directory).resolve()
    data = read(run_directory / 'detections.json')
    db = read(database)
    if data.get('automatic_identity', {}).get('database_sha256') != sha256(database):
        raise ValueError('Saved run and identity database differ; do not reconstruct with another catalog')
    model = db['board_model']
    if sha256(model['meta']) != model['meta_sha256']:
        raise ValueError('Class metadata changed')
    meta = read(model['meta'])['identity']
    class_names = Path(model['upstream']) / 'data/packs/set18/champions.json'
    if sha256(class_names) != db['sources']['class_names_sha256']:
        raise ValueError('Upstream class names changed')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target = Path(output) if output else OUTPUT / 'identity_diagnostics' / data['run_id'] / stamp
    target.mkdir(parents=True, exist_ok=False)
    image = Image.open(run_directory / 'source.png').convert('RGB')
    image.save(target / 'source.jpg', quality=92)
    audit = audit_mapping(db, meta, read(class_names))
    write_json(target / 'mapping_audit.json', audit)
    records, cards = [], []
    source_width, source_height = image.size
    h, w = meta['size']
    for row in data['records']:
        exported = dict(number=row['number'], hero_name=row.get('hero_name'), reason=row.get('reason'),
                        xyxy=row['xyxy'], variants=[])
        images = []
        for index, variant in enumerate(row.get('anchor_variants', [])):
            box = list(map(int, variant['context_xyxy']))
            left, top, right, bottom = box
            context = image.crop(box)
            # This is the RGB part resized exactly as board_worker.py does it,
            # before mean/std normalization. No predicted labels are painted onto it.
            rgb = cv2.resize(np.asarray(context, np.float32) / 255., (w, h), interpolation=cv2.INTER_LINEAR)
            rgb_name = f"piece_{row['number']:03d}_view_{index}_rgb.png"
            Image.fromarray(np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)).save(target / rgb_name)
            overlay = context.copy()
            draw = ImageDraw.Draw(overlay)
            x1, y1, x2, y2 = row['xyxy']
            draw.rectangle([x1-left, y1-top, x2-left-1, y2-top-1], outline='#00ff80', width=2)
            ax, ay = variant['anchor_xy']
            draw.ellipse([ax-left-3, ay-top-3, ax-left+3, ay-top+3], fill='#ff4040')
            context_name = f"piece_{row['number']:03d}_view_{index}_context.png"
            overlay.save(target / context_name)
            intersections = []
            for other in data['records']:
                if other['id'] == row['id']:
                    continue
                ox1, oy1, ox2, oy2 = other['xyxy']
                overlap = max(0, min(right, ox2)-max(left, ox1)) * max(0, min(bottom, oy2)-max(top, oy1))
                if overlap:
                    intersections.append(dict(number=other['number'],
                        fraction_of_other_box=overlap / max(1, (ox2-ox1)*(oy2-oy1))))
            bounded = max(0, min(right, source_width)-max(0, left)) * max(0, min(bottom, source_height)-max(0, top))
            v = dict(index=index, context_xyxy=box, anchor_xy=variant['anchor_xy'],
                     padding_fraction=1-bounded / max(1, context.width*context.height),
                     neighboring_boxes=intersections, input_rgb=rgb_name, context=context_name,
                     top3=variant['top3'])
            exported['variants'].append(v)
            ranked = '；'.join(f"{p['api_name']}：{p['score']:.3f}" for p in variant['top3'])
            images.append(f'<div><img src="{rgb_name}" alt="实际输入RGB"><img src="{context_name}" '
                          f'alt="框与锚点位置"><p>{escape(ranked)}</p></div>')
        records.append(exported)
        cards.append(f'<article><h2>#{row["number"]} {escape(row.get("hero_name", "unknown"))}</h2>'
                     f'<p>{escape(row.get("reason", ""))}</p><div class="views">'
                     + (''.join(images) or '未运行身份模型，没有可导出的输入。') + '</div></article>')
    ocr = dict(status='not_requested', rows=[])
    if shop_ocr:
        ocr = shop_text_evidence(image, data['automatic_identity']['shop']['results'], db['heroes'], target)
    summary = dict(schema_version=1, run_id=data['run_id'], created_utc=stamp,
        source_sha256=sha256(run_directory / 'source.png'), database_sha256=sha256(database),
        saved_detections_sha256=sha256(run_directory / 'detections.json'),
        model_hash_matches=sha256(model['path']) == model['sha256'],
        mapping_audit=audit, records=records, shop_text=ocr,
        identities_changed=False, labels_generated=False, accuracy_measured=False,
        input_semantics='Saved crop/anchor geometry; RGB reconstructed before normalization; fourth channel not visualized')
    write_json(target / 'diagnosis.json', summary)
    shop_cards = ''.join(f'<div><img src="{r["crop"]}" alt="游戏内名称"><p>商店{r["slot_index"]+1}：'
        f'{escape(r["hero_name"])} / {escape(r["reason"])}</p><small>'
        f'{escape(json.dumps(r["readings"], ensure_ascii=False))}</small></div>' for r in ocr['rows'])
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>身份识别输入诊断</title>'
        '<style>body{background:#0b1420;color:#eef4ff;font:16px/1.6 "Microsoft YaHei",sans-serif;'
        'max-width:1500px;margin:30px auto;padding:20px}article{background:#14253a;padding:20px;margin:20px 0;'
        'border-radius:12px}.views{display:flex;gap:20px;flex-wrap:wrap}.views>div{max-width:430px}'
        'img{max-width:224px;vertical-align:top;border:1px solid #567}p{overflow-wrap:anywhere}'
        'a{color:#67e6b7}small{display:block}</style><h1>身份识别输入诊断</h1>'
        f'<p>实际运行：{escape(data["run_id"])}</p><p>左图：模型读取的RGB部分，未绘制标注；'
        '右图：相同上下文中的YOLO框（绿）和目标锚点（红）。第四通道是锚点热图，未在这里显示。'
        '画廊中的紧框裁剪与此输入不同。</p><p>名称均为原有实验预测。此页面不修改识别结果、'
        '不生成训练标签，也没有测量真实身份准确率。</p>'
        f'<p>类别映射：{audit["class_count"]}类，{audit["resolved"]}类可唯一映射；'
        f'{audit["inconsistencies"]}处元数据不一致。映射一致不能证明视觉识别正确。</p>'
        '<p><a href="diagnosis.json">完整诊断JSON</a> · <a href="mapping_audit.json">类别映射核对</a></p>'
        '<h2>商店文字证据</h2><p>仅接受两个文字视图精确同名、分数达标、资源ID唯一，且与原画匹配一致的槽位。'
        '不会据此推断棋盘上同名英雄的位置。</p>' + (shop_cards or escape(ocr['status'])) + ''.join(cards) + '</html>')
    (target / 'index.html').write_text(page, encoding='utf-8')
    return target, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', type=Path, help='Saved detection directory; defaults to latest')
    parser.add_argument('--output', type=Path, help='New, nonexisting diagnostic directory')
    parser.add_argument('--shop-ocr', action='store_true')
    args = parser.parse_args()
    run = args.run
    if run is None:
        runs = sorted((OUTPUT / 'detections').glob('*/detections.json'), key=lambda p: p.stat().st_mtime)
        if not runs:
            parser.error('No saved detection runs')
        run = runs[-1].parent
    target, summary = export_diagnostics(run, args.output, shop_ocr=args.shop_ocr)
    print(json.dumps(dict(output=str(target), mapping_inconsistencies=summary['mapping_audit']['inconsistencies'],
        exported_pieces=len(summary['records']), shop_text_accepted=summary['shop_text'].get('accepted'),
        identities_changed=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
