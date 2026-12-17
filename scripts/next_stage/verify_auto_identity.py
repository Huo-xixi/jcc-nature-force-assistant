"""Actual mobile screenshot inference, synthetic self-checks, provenance and preservation."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageChops, ImageEnhance
from vision.auto_identity.catalog import OUTPUT, read
from vision.auto_identity.recognize import annotate_run, recognize_shop, shop_regions
from vision.piece_pipeline.common import DEFAULT_OUTPUT, sha256, write_json, write_csv
from vision.piece_pipeline.detect import load_detector, run_detection


def main():
    output = OUTPUT / 'acceptance'
    output.mkdir(exist_ok=True)
    db = read(OUTPUT / 'hero_database.json')
    originals = read(DEFAULT_OUTPUT / 'audit/original_fingerprints.json')
    source_weights = db['board_model']['sha256']
    detector = load_detector()
    raw = ROOT.parent / 'jcc 截图/VideoRecords'
    members = ROOT / 'data/raw/screenshots/member-b/mumu-captures'
    sources = [(raw / 'frames_7/frame_00060.jpg', 'capture7_unknown_match'),
               (raw / 'frames_7/frame_00093.jpg', 'capture7_unknown_match_combat'),
               (raw / 'frames_7/frame_00160.jpg', 'capture7_unknown_match'),
               (raw / '第六次采集/frames_6/frame_00081.jpg', 'capture6_unknown_match'),
               (members / 'MuMu-20261020-000821-715.png', 'member_b'),
               (members / 'MuMu-20261020-001159-656.png', 'member_b'),
               (members / 'MuMu-20261020-001739-627.png', 'member_b')]
    reference_hashes = {x['image_sha256'] for x in db['heroes']}
    rows, missing = [], []
    crop_count = 0
    for path, group in sources:
        if not path.is_file():
            missing.append(str(path))
            continue
        begin = time.perf_counter()
        detection_begin = time.perf_counter()
        data = run_detection(path, OUTPUT / 'detections', device='0', detector=detector)
        detection_seconds = time.perf_counter() - detection_begin
        data = annotate_run(data)
        folder = Path(data['directory'])
        with Image.open(folder / 'source.png') as source:
            for record in data['records']:
                with Image.open(folder / record['crop']) as crop:
                    assert ImageChops.difference(crop.convert('RGB'), source.crop(record['xyxy'])).getbbox() is None
                assert record['localization_origin'] == 'model_prediction_not_ground_truth'
                assert record['identity_status'] != 'human_confirmed'
                crop_count += 1
        source_hash = sha256(path)
        assert source_hash not in reference_hashes
        a = data['automatic_identity']
        reasons = dict(Counter(x['reason'] for x in data['records']))
        rows.append(dict(source=str(path), source_sha256=source_hash, source_group=group, run_id=data['run_id'],
            directory=data['directory'], count=data['count'], board_named=sum(bool(x.get('hero_id')) for x in data['records']),
            board_unknown=sum(not x.get('hero_id') for x in data['records']),
            shop_named=sum(x['accepted'] for x in a['shop']['results']), shop_slots=len(a['shop']['results']),
            board_status=a['board']['status'], reasons=reasons, detection_seconds=detection_seconds,
            identity_seconds=a['elapsed_seconds'], total_seconds=time.perf_counter()-begin,
            identity_truth_available=False, shop_reference_file_disjoint=True,
            board_training_overlap='cannot_verify_upstream_private_training_images',
            geometry_calibration_input=False))
        print(json.dumps(rows[-1], ensure_ascii=True), flush=True)
        write_json(output / 'real_screenshot_results.json', rows)
    # Synthetic consistency checks are explicitly separate from real screenshots.
    synthetic = []
    for size in ((1920, 1092), (1920, 1080)):
        im = Image.new('RGB', size, 'black')
        ids = ['1500', '2500', '3500', '4500', '5450']
        for hero_id, (x, y, w, h, art) in zip(ids, shop_regions(size)):
            hero = next(x for x in db['heroes'] if x['hero_id'] == hero_id)
            with Image.open(hero['reference_image']) as opened:
                image = ImageEnhance.Brightness(opened.convert('RGB')).enhance(.87).resize((w-10, art))
            im.paste(image, (x+6, y+5))
        im.save(output / f'synthetic_{size[1]}.png')
        result = recognize_shop(im, db)
        observed = [x['hero_id'] for x in result['results']]
        synthetic.append(dict(size=size, expected=ids, predicted=observed, passed=ids==observed,
            domain='synthetic_shop_artwork', independence='same_artwork_family_self_check_not_accuracy'))
    for size in ((1920, 1080), (1920, 1092)):
        result = recognize_shop(Image.new('RGB', size, 'black'), db)
        assert all(x['hero_id'] is None for x in result['results'])
    changed = [p for p, h in originals.items() if not Path(p).is_file() or sha256(p) != h]
    assert not changed, changed
    assert sha256(db['board_model']['path']) == source_weights
    with (DEFAULT_OUTPUT/'third_training_candidate/manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        import csv
        candidate = list(csv.DictReader(f))
    assert sum(x['split']=='val' for x in candidate)==30 and sum(x['split']=='train' for x in candidate)==121
    assert not {x['image_sha256'] for x in candidate if x['split']=='train'} & {x['image_sha256'] for x in candidate if x['split']=='val'}
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), real_screenshots=len(rows), missing_sources=missing,
        actual_inference=rows, synthetic_self_checks=synthetic, synthetic_passed=all(x['passed'] for x in synthetic),
        original_files_checked=len(originals), original_files_changed=changed, external_weight_unchanged=True,
        crops_pixel_verified=crop_count, board_named_total=sum(x['board_named'] for x in rows),
        board_unknown_total=sum(x['board_unknown'] for x in rows), shop_named_total=sum(x['shop_named'] for x in rows),
        median_total_seconds=statistics.median(x['total_seconds'] for x in rows),
        p95_total_seconds=sorted(x['total_seconds'] for x in rows)[-1],
        median_identity_seconds=statistics.median(x['identity_seconds'] for x in rows),
        precision=None, recall=None, real_accuracy=None, source_truth='No independent real identity ground truth',
        no_human_identity_labeling=True, no_prediction_retraining=True, long_training_started=False,
        independent_real_identity_test_set=False,
        third_yolo_candidate=dict(train=121, development_val=30, new_approved=0))
    write_json(output / 'verification.json', report)
    write_csv(output / 'real_screenshot_results.csv', rows)
    print(json.dumps({k:v for k,v in report.items() if k not in ('actual_inference','synthetic_self_checks')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
