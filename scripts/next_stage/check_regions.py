"""Reuse the existing fixed-threshold evaluator on copies of development data."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/yolo_audit'))
from vision.piece_pipeline.common import DEFAULT_OUTPUT, read_json, write_json
from analyze_baseline_errors import main as evaluate_regions


if __name__ == '__main__':
    report = DEFAULT_OUTPUT / 'acceptance/fixed_threshold'
    report.mkdir(parents=True, exist_ok=True)
    summary = read_json(DEFAULT_OUTPUT / 'audit/summary.json')
    write_json(report / 'status.json', dict(active_run=summary['runs'][-1]['run'], best=summary['runs'][-1]['best'],
        release=dict(data_yaml=str(DEFAULT_OUTPUT / 'third_training_candidate/data.yaml'))))
    evaluate_regions(report)
