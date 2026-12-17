"""Inventory and detect seven capture sets; all grouping outputs are unreviewed."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from vision.piece_pipeline.common import PROJECT, DEFAULT_OUTPUT, capture_group, sha256, write_json
from vision.piece_pipeline.detect import load_detector, bounded_box

DEFAULT_GROUP_ROOT = PROJECT / 'artifacts/identity_groups_20261117'
RAW_ROOT = PROJECT.parent / 'jcc 截图/VideoRecords'


def inventory(output, source_root=RAW_ROOT):
    candidates = []
    ignored = Counter()
    for path in sorted(source_root.rglob('*')):
        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
            continue
        if not re.fullmatch(r'frames(?:_[1-7])?', path.parent.name):
            ignored['derived_or_non_raw_directory'] += 1
            continue
        group = capture_group(path)
        if group not in {f'capture{i}' for i in range(1, 8)}:
            ignored['unknown_capture'] += 1
            continue
        candidates.append((path, group))
    audit = DEFAULT_OUTPUT / 'audit/all_source_images.csv'
    expected = list(csv.DictReader(audit.open(encoding='utf-8-sig', newline=''))) if audit.is_file() else []
    protected = set()
    historical = DEFAULT_OUTPUT / 'audit/verified_historical_manifest.csv'
    if historical.is_file():
        for row in csv.DictReader(historical.open(encoding='utf-8-sig', newline='')):
            if row['split'] == 'val':
                protected.add(row['image_sha256'])
    by_hash, errors = {}, []
    for i, (path, group) in enumerate(candidates):
        try:
            digest = sha256(path)
            with Image.open(path) as im:
                im.verify()
            if digest in by_hash:
                by_hash[digest]['aliases'].append(dict(path=str(path), capture=group))
                continue
            by_hash[digest] = dict(id=digest[:20], path=str(path), sha256=digest,
                capture=group, aliases=[dict(path=str(path), capture=group)],
                protected_development=digest in protected or group == 'capture1')
        except Exception as error:
            errors.append(dict(path=str(path), error=str(error)))
    rows = list(by_hash.values())
    for row in rows:
        row['capture_groups'] = sorted({x['capture'] for x in row['aliases']})
        row['protected_development'] |= 'capture1' in row['capture_groups']
    missing = [r['source_image'] for r in expected if r['image_sha256'] not in by_hash]
    report = dict(raw_files=len(candidates), unique_images=len(rows), byte_duplicates=len(candidates)-len(rows)-len(errors),
        per_capture=dict(Counter(group for _, group in candidates)), errors=errors, ignored=dict(ignored),
        historical_audit_images=len(expected), missing_from_previous_audit=missing,
        all_seven_present=set(x['capture'] for x in rows) == {f'capture{i}' for i in range(1, 8)},
        training_source_season='自然之力', season_basis='user_confirmation_2026-11-16',
        capture_folders_proven_independent_matches=False, images=rows)
    write_json(output / 'inventory.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in {'images','missing_from_previous_audit'}},ensure_ascii=True), flush=True)
    return report


def detect_all(output, device='0'):
    output.mkdir(parents=True, exist_ok=True)
    inv_path = output / 'inventory.json'
    inv = json.loads(inv_path.read_text(encoding='utf-8')) if inv_path.is_file() else inventory(output)
    for directory in ('crops','sources','detections'):
        (output / directory).mkdir(exist_ok=True)
    model, weights = load_detector()
    fingerprint = sha256(weights)
    rows = inv['images']
    started = time.time()
    for batch_start in range(0, len(rows), 12):
        batch = rows[batch_start:batch_start+12]
        todo = [r for r in batch if not (output / 'detections' / (r['id']+'.json')).is_file()]
        if not todo:
            continue
        images=[]
        for row in todo:
            if sha256(row['path']) != row['sha256']:
                raise ValueError('Source changed: '+row['path'])
            with Image.open(row['path']) as opened:
                images.append(ImageOps.exif_transpose(opened).convert('RGB'))
        predictions = model.predict(images, conf=.25, iou=.6, imgsz=640, device=device, classes=[0],verbose=False)
        for row, im, pred in zip(todo,images,predictions):
            records=[]
            w,h=im.size
            preview=ImageOps.contain(im,(1280,900))
            preview.save(output / 'sources' / (row['id']+'.jpg'),quality=90)
            for raw,conf in zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.conf.cpu().tolist()):
                box=bounded_box(raw,w,h)
                if box is None:
                    continue
                crop=im.crop(box)
                cid=f"{row['id']}_{len(records)+1:03d}"
                file='crops/'+cid+'.png'
                crop.save(output/file)
                gray=cv2.cvtColor(np.asarray(crop),cv2.COLOR_RGB2GRAY)
                sharpness=float(cv2.Laplacian(gray,cv2.CV_32F).var())
                flags=[]
                if min(crop.size)<24: flags.append('small_crop')
                if sharpness<35: flags.append('blurred_crop')
                if box[1] > .80*h: flags.append('bottom_ui_region')
                records.append(dict(id=cid,source_id=row['id'],source_path=row['path'],source_sha256=row['sha256'],
                    capture=row['capture'],capture_groups=row['capture_groups'],protected_development=row['protected_development'],
                    xyxy=box,width=w,height=h,confidence=float(conf),crop=file,crop_sha256=sha256(output/file),
                    sharpness=sharpness,quality_flags=flags,localization_origin='yolo_prediction',
                    identity_status='unreviewed',hero_id=None,hero_name=None))
            write_json(output/'detections'/(row['id']+'.json'),dict(source=row,records=records,model_sha256=fingerprint))
        print(json.dumps(dict(stage='detect',processed=min(batch_start+12,len(rows)),total=len(rows),elapsed=round(time.time()-started,1))),flush=True)
    all_records=[]
    for row in rows:
        data=json.loads((output/'detections'/(row['id']+'.json')).read_text(encoding='utf-8'))
        if data['model_sha256'] != fingerprint: raise ValueError('Detector changed during resumable build')
        all_records.extend(data['records'])
    write_json(output/'crops.json',all_records)
    write_json(output/'detection_summary.json',dict(images=len(rows),crops=len(all_records),
        by_capture=dict(Counter(x['capture'] for x in all_records)),model=str(weights),model_sha256=fingerprint,
        source_files_modified=False,training_started=False))
    print(json.dumps(dict(stage='detection_complete',images=len(rows),crops=len(all_records))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_GROUP_ROOT)
    parser.add_argument('--device',default='0')
    args=parser.parse_args()
    detect_all(args.output,args.device)
