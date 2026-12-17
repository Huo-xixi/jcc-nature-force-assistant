"""Actual YOLO inference, bounded pixel crops and immutable run metadata."""
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import uuid

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .common import DEFAULT_OUTPUT, capture_group, latest_weight, sha256, write_csv, write_json


def bounded_box(xyxy, width, height):
    if len(xyxy) != 4 or not all(math.isfinite(float(x)) for x in xyxy):
        return None
    a, b, c, d = map(float, xyxy)
    if a >= c or b >= d:
        return None
    x1, y1 = max(0, min(width, math.floor(a))), max(0, min(height, math.floor(b)))
    x2, y2 = max(0, min(width, math.ceil(c))), max(0, min(height, math.ceil(d)))
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


def load_detector(weights=None):
    from ultralytics import YOLO
    weights = Path(weights or latest_weight()).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    if dict(model.names) != {0: 'chess_piece'}:
        raise ValueError(f'Expected the single-class chess_piece detector, found {model.names}')
    return model, weights


def run_detection(image_path, output_root=DEFAULT_OUTPUT / 'detections', weights=None,
                  conf=0.25, iou=0.6, imgsz=640, device='cpu', detector=None, source_group=None):
    if not 0 < conf <= 1 or not 0 < iou <= 1:
        raise ValueError('conf and iou must be in (0, 1]')
    image_path = Path(image_path).resolve()
    source_hash = sha256(image_path)
    actual_group = capture_group(image_path)
    audit = Path(output_root).resolve().parent / 'audit/all_source_images.csv'
    if not audit.is_file():
        audit = DEFAULT_OUTPUT / 'audit/all_source_images.csv'
    if actual_group == 'unknown' and audit.is_file():
        with audit.open(encoding='utf-8-sig', newline='') as f:
            matches = {r['capture'] for r in csv.DictReader(f) if r['image_sha256'] == source_hash}
        if 'capture1' in matches:
            actual_group = 'capture1'
        elif len(matches) == 1:
            actual_group = next(iter(matches))
    if actual_group == 'capture1' and source_group and source_group != 'capture1':
        raise ValueError('capture1 development validation must remain isolated')
    group = source_group or actual_group
    if group == 'unknown':
        group = 'unknown_unverified_match'
    with Image.open(image_path) as opened:
        # Metadata coordinates explicitly refer to the EXIF-corrected RGB source copy.
        image = ImageOps.exif_transpose(opened).convert('RGB')
    model, weights = detector or load_detector(weights)
    weights = Path(weights)
    result = model.predict(source=image, conf=conf, iou=iou, imgsz=imgsz, device=device,
                           classes=[0], save=False, verbose=False)[0]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    out = Path(output_root).resolve() / stamp
    (out / 'crops').mkdir(parents=True, exist_ok=False)
    image.save(out / 'source.png')
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22) if Path('C:/Windows/Fonts/arial.ttf').exists() else ImageFont.load_default()
    width, height = image.size
    records, rejected = [], []
    for raw, confidence, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        box = bounded_box(raw, width, height)
        if box is None or int(cls) != 0 or not math.isfinite(confidence):
            rejected.append(dict(raw_xyxy=raw, confidence=confidence, reason='invalid/empty/non-piece box'))
            continue
        number = len(records) + 1
        crop_name = f'crops/piece_{number:03}.png'
        image.crop(tuple(box)).save(out / crop_name)
        row = dict(id=f'{stamp}_{number:03}', number=number, source_image=str(image_path), source_sha256=source_hash,
                   source_copy='source.png', source_group=group, width=width, height=height,
                   xyxy=box, raw_xyxy=raw, x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                   confidence=float(confidence), detection_class=0, detection_name='chess_piece', crop=crop_name,
                   crop_sha256=sha256(out / crop_name), hero_id=None, hero_name='身份待识别', identity_status='unreviewed',
                   localization_origin='model_prediction_not_ground_truth')
        records.append(row)
        draw.rectangle(box, outline='#42edb0', width=3)
        text = f'#{number:02} {confidence:.2f}'
        bounds = draw.textbbox((box[0], max(0, box[1] - 27)), text, font=font)
        draw.rectangle(bounds, fill='#102834')
        draw.text((bounds[0], bounds[1] - 4), text, font=font, fill='white')
    preview.save(out / 'preview.jpg', quality=94)
    tile_w, tile_h, columns = 210, 215, 6
    sheet = Image.new('RGB', (tile_w * columns, max(1, math.ceil(len(records) / columns)) * tile_h), '#10212d')
    sd = ImageDraw.Draw(sheet)
    for i, row in enumerate(records):
        with Image.open(out / row['crop']) as crop:
            tile = ImageOps.contain(crop, (190, 165))
        x, y = i % columns * tile_w, i // columns * tile_h
        sheet.paste(tile, (x + (tile_w - tile.width) // 2, y + 8))
        sd.text((x + 12, y + 178), f"#{row['number']:02}  {row['confidence']:.3f}", font=font, fill='white')
    sheet.save(out / 'crops_contact_sheet.jpg', quality=94)
    metadata = dict(schema_version=1, run_id=stamp, created_utc=datetime.now(timezone.utc).isoformat(),
                    directory=str(out), source_image=str(image_path), source_sha256=sha256(image_path),
                    coordinate_space='EXIF-transposed RGB source.png, xyxy, right/bottom exclusive',
                    model=str(weights), model_sha256=sha256(weights), parameters=dict(conf=conf, iou=iou, imgsz=imgsz, device=device),
                    width=width, height=height, count=len(records), records=records, rejected_boxes=rejected,
                    hero_classifier=None, identity_note='No reviewed board-piece classifier is configured. All identities pending.')
    write_json(out / 'detections.json', metadata)
    write_csv(out / 'detections.csv', records, list(records[0]) if records else ['id', 'source_image', 'crop', 'confidence', 'hero_name'])
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT / 'detections')
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--iou', type=float, default=.6)
    p.add_argument('--device', default='cpu')
    p.add_argument('--source-group', help='Match/video group, if known')
    a = p.parse_args()
    result = run_detection(a.image, a.output, a.weights, a.conf, a.iou, device=a.device, source_group=a.source_group)
    print(f"Detected {result['count']} pieces; saved: {result['directory']}")


if __name__ == '__main__':
    main()
