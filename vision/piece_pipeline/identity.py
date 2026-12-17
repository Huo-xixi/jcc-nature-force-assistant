"""Append-only manual crop identity review and group-separated classification export."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import shutil
import threading
import uuid

from .common import DEFAULT_OUTPUT, PROJECT, read_json, sha256, write_csv, write_json

LOCK = threading.RLock()


def catalog():
    data = read_json(PROJECT / 'vision/shop_manifest.json')
    return [dict(id=str(c['id']), name=c['name'], season=data['season'], version=data['version']) for c in data['champions']]


def events(root):
    path = Path(root) / 'identity_review' / 'events.jsonl'
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def find_crop(root, run_id, crop_id):
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('Invalid run id')
    folder = (Path(root) / 'detections' / run_id).resolve()
    if not folder.is_relative_to((Path(root) / 'detections').resolve()):
        raise ValueError('Invalid detection folder')
    data = read_json(folder / 'detections.json')
    found = [r for r in data['records'] if r['id'] == crop_id]
    if len(found) != 1:
        raise ValueError('Unknown crop id')
    row = found[0]
    crop = (folder / row['crop']).resolve()
    if not crop.is_relative_to(folder) or sha256(crop) != row['crop_sha256']:
        raise ValueError('Crop bytes changed; identity approval is stale')
    if sha256(Path(row['source_image'])) != row['source_sha256']:
        raise ValueError('Original image changed; identity approval is stale')
    return folder, row


def save_review(root, payload):
    with LOCK:
        folder, row = find_crop(root, payload.get('run_id'), payload.get('crop_id'))
        if payload.get('confirmed') is not True or payload.get('crop_is_valid') is not True:
            raise ValueError('Explicit identity and crop-validity confirmation required')
        reviewer = str(payload.get('reviewer', '')).strip()
        if not reviewer or len(reviewer) > 80:
            raise ValueError('A reviewer name (1–80 characters) is required')
        hero_id = str(payload.get('hero_id', '')).strip()
        known = {x['id']: x for x in catalog()}
        name = str(payload.get('hero_name', '')).strip()
        if hero_id in known:
            if name and name != known[hero_id]['name']:
                raise ValueError('Catalog name/ID mismatch')
            name = known[hero_id]['name']
        else:
            # Custom labels can cover a different season but must be explicit and namespaced.
            if hero_id or not name or len(name) > 80:
                raise ValueError('Choose a catalog ID, or leave ID blank and enter a custom hero name')
            import hashlib
            hero_id = 'custom_' + hashlib.sha256(name.encode('utf-8')).hexdigest()[:12]
        group = str(payload.get('source_group') or row['source_group']).strip()
        if len(group) > 120 or not group:
            raise ValueError('Invalid match/video group')
        # A caller cannot reassign the protected development group.
        if row['source_group'] == 'capture1' and group != 'capture1':
            raise ValueError('capture1 development validation must stay isolated')
        event = dict(schema_version=1, event_id=uuid.uuid4().hex, timestamp_utc=datetime.now(timezone.utc).isoformat(),
            run_id=payload['run_id'], crop_id=row['id'], hero_id=hero_id, hero_name=name,
            reviewer=reviewer, confirmed=True, crop_is_valid=True, source_group=group,
            source_sha256=row['source_sha256'], crop_sha256=row['crop_sha256'], xyxy=row['xyxy'],
            origin='explicit_identity_review_ui', localization_ground_truth=False,
            note=str(payload.get('note', ''))[:2000])
        path = Path(root) / 'identity_review/events.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(event, ensure_ascii=False) + '\n')
            f.flush()
            import os
            os.fsync(f.fileno())
        return event


def export_classification(root=DEFAULT_OUTPUT):
    """Latest explicit reviews only; identical source+box cannot cross splits."""
    root = Path(root)
    with LOCK:
        latest = {}
        for event in events(root):
            latest[event['crop_id']] = event
        approved = []
        for e in latest.values():
            if not e.get('confirmed') or not e.get('crop_is_valid') or e.get('origin') != 'explicit_identity_review_ui':
                continue
            folder, row = find_crop(root, e['run_id'], e['crop_id'])
            if row['crop_sha256'] != e['crop_sha256'] or row['source_sha256'] != e['source_sha256']:
                raise ValueError('Stale approval; re-review the crop')
            approved.append((e, folder, row))
        # Same full screenshot must stay in one group, including duplicate inference runs.
        source_groups = {}
        for e, _, row in approved:
            old = source_groups.setdefault(row['source_sha256'], e['source_group'])
            if old != e['source_group']:
                raise ValueError('The same screenshot was assigned to different source groups')
        groups = sorted({e['source_group'] for e, _, _ in approved if not e['source_group'].startswith('unknown')})
        val_group = 'capture1' if 'capture1' in groups else (groups[-1] if len(groups) >= 2 else None)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
        out = root / 'identity_review' / 'exports' / stamp
        out.mkdir(parents=True, exist_ok=False)
        for split in ('train', 'val', 'review_only'):
            (out / split).mkdir()
        seen, rows = {}, []
        for e, folder, row in approved:
            key = (row['source_sha256'], tuple(row['xyxy']))
            if key in seen:
                if seen[key] != e['hero_id']:
                    raise ValueError('Conflicting labels for the same source crop')
                continue
            seen[key] = e['hero_id']
            if e['source_group'].startswith('unknown') or val_group is None:
                split = 'review_only'
            else:
                split = 'val' if e['source_group'] == val_group else 'train'
            dest = out / split / e['hero_id'] / (row['id'] + '.png')
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(folder / row['crop'], dest)
            assert sha256(dest) == e['crop_sha256']
            rows.append(dict(**e, split=split, file=str(dest), original_crop=str(folder / row['crop'])))
        counts = Counter((r['hero_id'], r['split']) for r in rows)
        classes = sorted({r['hero_id'] for r in rows})
        ready = len(classes) >= 2 and all(counts[c, 'train'] and counts[c, 'val'] for c in classes)
        report = dict(directory=str(out), approved_unique_crops=len(rows), classes=len(classes),
            split_counts=dict(Counter(r['split'] for r in rows)), training_ready=bool(ready), training_started=False,
            grouping='Whole capture/video groups. capture1 is always validation; unknown groups review_only.',
            limitation='At least two classes with reviewed crops in train and val are needed for a minimal experiment. Capture folders are not proven independent matches.',
            independent_test=False)
        write_csv(out / 'manifest.csv', rows, list(rows[0]) if rows else ['crop_id', 'hero_id', 'hero_name', 'split', 'file', 'reviewer'])
        write_json(out / 'classes.json', {r['hero_id']: r['hero_name'] for r in rows})
        write_json(out / 'EXPORT_STATUS.json', report)
        write_json(out / 'review_events_snapshot.json', list(latest.values()))
        return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--export', action='store_true', required=True)
    print(json.dumps(export_classification(p.parse_args().root), ensure_ascii=True, indent=2))
