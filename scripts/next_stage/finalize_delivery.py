"""Final read-only integrity checks and evidence index for the delivered stage."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageChops
from vision.piece_pipeline.common import DEFAULT_OUTPUT, read_json, sha256, write_json


def main():
    out = DEFAULT_OUTPUT
    original = read_json(out / 'audit/original_fingerprints.json')
    changed = [str(p) for p, h in original.items() if not Path(p).is_file() or sha256(p) != h]
    assert not changed, changed
    candidate = out / 'third_training_candidate'
    with (candidate / 'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert sha256(r['image']) == r['image_sha256'] and sha256(r['label']) == r['label_sha256']
    val = [r for r in rows if r['split'] == 'val']
    train = [r for r in rows if r['split'] == 'train']
    assert len(val) == 30 and len(train) == 121
    assert not {r['image_sha256'] for r in train} & {r['image_sha256'] for r in val}
    runs, crops, distinct = [], 0, set()
    for p in sorted((out / 'detections').glob('*/detections.json')):
        d = read_json(p)
        folder = p.parent
        with Image.open(folder / 'source.png') as source:
            for r in d['records']:
                x1, y1, x2, y2 = r['xyxy']
                assert 0 <= x1 < x2 <= source.width and 0 <= y1 < y2 <= source.height
                with Image.open(folder / r['crop']) as crop:
                    assert not ImageChops.difference(crop.convert('RGB'), source.crop(tuple(r['xyxy']))).getbbox()
                assert sha256(folder / r['crop']) == r['crop_sha256']
                assert r['hero_id'] is None and r['identity_status'] == 'unreviewed'
                crops += 1
        with (folder / 'detections.csv').open(encoding='utf-8-sig', newline='') as f:
            assert len(list(csv.DictReader(f))) == d['count']
        distinct.add(d['source_sha256'])
        runs.append(dict(run_id=d['run_id'], count=d['count'], source_image=d['source_image']))
    browser = read_json(out / 'acceptance/browser_acceptance.json')
    assert browser['passed'] and not browser['errors']
    log = (out / 'unit_tests.log').read_text(encoding='utf-8')
    assert '\nOK\n' in log.replace('\r\n', '\n')
    screenshots = sorted((out / 'screenshots').glob('*.png'))
    assert len(screenshots) == 5
    for p in screenshots:
        with Image.open(p) as im:
            im.load()
    ledger = out / 'identity_review/events.jsonl'
    assert not ledger.is_file() or not ledger.read_text(encoding='utf-8').strip()
    report = dict(finalized_utc=datetime.now(timezone.utc).isoformat(), passed=True,
        original_files_checked=len(original), original_files_changed=[], historical_weight_files=17,
        candidate_train=121, candidate_development_val=30, candidate_new_images=0,
        actual_inference_runs=runs, distinct_input_file_hashes=len(distinct), crop_files_pixel_verified=crops,
        browser_acceptance_tests=len(browser['tests']), browser_errors=[], screenshots=[str(p) for p in screenshots],
        identity_approved_crops=0, classifier_available=False, independent_test_available=False, training_started=False)
    write_json(out / 'acceptance/FINAL_ACCEPTANCE.json', report)
    print(f'PASS: {len(original)} original files unchanged; {crops} crops verified; five actual browser screenshots.')


if __name__ == '__main__':
    main()
