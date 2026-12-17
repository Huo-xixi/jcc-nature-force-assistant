"""Correct ONLY this stage's generated metadata, keeping backups and an explicit delta."""
from pathlib import Path
import csv
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vision.piece_pipeline.common import DEFAULT_OUTPUT, capture_group, read_json, write_json, write_csv

if __name__ == '__main__':
    out = DEFAULT_OUTPUT
    ledger = out / 'identity_review/events.jsonl'
    if ledger.is_file() and ledger.read_text(encoding='utf-8').strip():
        raise RuntimeError('Manual labels exist; do not migrate reviewed records without re-review.')
    plan = []
    for base in ('detections', 'edge_cases'):
        for file in (out / base).glob('*/detections.json'):
            data = read_json(file)
            group = capture_group(data['source_image'])
            if group == 'unknown':
                continue
            changes = [dict(crop_id=r['id'], before=r['source_group'], after=group) for r in data['records'] if r['source_group'] != group]
            if changes:
                plan.append(dict(file=str(file), group=group, changes=changes))
    write_json(out / 'corrections/source_group_delta.json', dict(scope='Generated metadata only; no source image/label or crop bytes change', changes=plan))
    for item in plan:
        file = Path(item['file'])
        backup = out / 'corrections/before' / file.parent.name / 'detections.json'
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, backup)
        csvfile = file.with_suffix('.csv')
        if csvfile.is_file():
            shutil.copy2(csvfile, backup.with_suffix('.csv'))
        data = read_json(file)
        for row in data['records']:
            row['source_group'] = item['group']
        data['metadata_correction'] = 'Source-frame group takes precedence over experiment folder name; see corrections/source_group_delta.json'
        write_json(file, data)
        write_csv(csvfile, data['records'])
    print(f'Corrected generated metadata for {len(plan)} runs; original input files unchanged.')
