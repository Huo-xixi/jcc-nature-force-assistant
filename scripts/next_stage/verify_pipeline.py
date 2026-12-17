"""Run real inference, byte-for-byte crop checks, validation, and preservation checks."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageChops
from vision.piece_pipeline.common import DEFAULT_OUTPUT, read_json, sha256, write_json
from vision.piece_pipeline.detect import load_detector, run_detection
from vision.piece_pipeline.identity import export_classification


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--device', default='0')
    p.add_argument('--validate', action='store_true')
    a = p.parse_args()
    out = a.root.resolve()
    summary = read_json(out / 'audit/summary.json')
    detector = load_detector(summary['runs'][-1]['best'])
    sources = [Path(summary['runs'][-1]['members']['val'][0])]
    for group in ('capture6', 'capture7'):
        import csv
        with (out / 'audit/all_source_images.csv').open(encoding='utf-8-sig', newline='') as f:
            row = next(r for r in csv.DictReader(f) if r['capture'] == group)
        sources.append(Path(row['source_image']))
    results = []
    for source in sources:
        data = run_detection(source, out / 'detections', device=a.device, detector=detector)
        folder = Path(data['directory'])
        with Image.open(folder / 'source.png') as source_image:
            for r in data['records']:
                x1, y1, x2, y2 = r['xyxy']
                assert 0 <= x1 < x2 <= data['width'] and 0 <= y1 < y2 <= data['height']
                with Image.open(folder / r['crop']) as crop:
                    assert crop.size == (x2 - x1, y2 - y1)
                    assert ImageChops.difference(crop.convert('RGB'), source_image.crop(tuple(r['xyxy']))).getbbox() is None
                assert r['hero_id'] is None and r['hero_name'] == '身份待识别'
                assert sha256(folder / r['crop']) == r['crop_sha256']
        assert len(data['records']) == data['count']
        results.append(dict(run_id=data['run_id'], source=str(source), count=data['count'], crop_bytes_verified=True,
            pending_identities=True, directory=str(folder)))
    zero = run_detection(sources[0], out / 'edge_cases', conf=1.0, device=a.device, detector=detector)
    assert zero['count'] == 0 and (Path(zero['directory']) / 'detections.csv').is_file()
    # One CPU run verifies the default no-GPU launcher path without retraining anything.
    cpu = run_detection(sources[0], out / 'edge_cases', device='cpu', detector=load_detector(summary['runs'][-1]['best']))
    assert cpu['count'] > 0
    validation = None
    if a.validate:
        from ultralytics import YOLO
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        metrics = YOLO(summary['runs'][-1]['best']).val(data=str(out / 'third_training_candidate/data.yaml'),
            imgsz=640, batch=8, device=a.device, workers=0, half=False, plots=True,
            project=str(out / 'validation'), name=stamp, exist_ok=False)
        validation = dict(metrics=metrics.results_dict, directory=str(metrics.save_dir),
            data=str(out / 'third_training_candidate/data.yaml'), weights=summary['runs'][-1]['best'],
            kind='Existing 30-image development validation; not an independent test', training_started=False)
        write_json(out / 'acceptance/current_best_validation.json', validation)
    export = export_classification(out)
    assert not export['training_ready'] and export['approved_unique_crops'] == 0
    original = read_json(out / 'audit/original_fingerprints.json')
    changed = [path for path, digest in original.items() if not Path(path).is_file() or sha256(path) != digest]
    assert not changed, changed
    report = dict(actual_inference_runs=results, crop_count_verified=sum(r['count'] for r in results),
        zero_detection_case_passed=True, cpu_inference_count=cpu['count'], development_validation=validation,
        original_fingerprint_files_checked=len(original), original_files_changed=changed,
        empty_classification_export=export, training_started=False,
        limitations='Detection can include false positives/misses. No hero identities approved. No independent test metrics.')
    write_json(out / 'acceptance/verification.json', report)
    print(report)


if __name__ == '__main__':
    main()
