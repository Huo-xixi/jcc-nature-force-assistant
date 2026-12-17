from pathlib import Path
import csv
import hashlib
import json
import re

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT / 'artifacts' / 'next_stage_20261115'
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ['id']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def capture_group(path):
    text = str(path)
    # Source filename wins over experiment folders such as yolo_capture45_... .
    m = re.search(r'(?:^|[\\/])capture(\d+)_frame_', text)
    if m:
        return 'capture' + m[1]
    for number, word in enumerate(['一', '二', '三', '四', '五', '六', '七', '八', '九', '十'], 1):
        if '第' + word + '次采集' in text:
            return f'capture{number}'
    m = re.search(r'(?:^|[\\/])(?:frames_|capture)(\d+)(?:[\\/]|$)', text)
    return 'capture' + m[1] if m else 'unknown'


def find_runs(workspace=None):
    """Read actual training args; select by dataset size, never filename alone."""
    import yaml
    workspace = Path(workspace or PROJECT.parent)
    runs = []
    for base in (workspace / 'runs', PROJECT / 'runs'):
        if not base.is_dir():
            continue
        for args in base.rglob('args.yaml'):
            cfg = yaml.safe_load(args.read_text(encoding='utf-8-sig'))
            data = Path(cfg.get('data', ''))
            if not data.is_file() or 'GoldenSpatulaAI' not in str(args):
                continue
            dc = yaml.safe_load(data.read_text(encoding='utf-8-sig'))
            root = Path(dc.get('path', str(data.parent)))
            if not root.is_absolute():
                root = data.parent / root
            split_paths = {s: root / dc[s] for s in ('train', 'val')}
            if not all(p.is_dir() for p in split_paths.values()):
                raise ValueError(f'Unsupported/missing dataset split: {data}')
            members = {s: sorted(p for p in d.rglob('*') if p.suffix.lower() in IMAGE_EXT) for s, d in split_paths.items()}
            best = args.parent / 'weights' / 'best.pt'
            results = args.parent / 'results.csv'
            metrics = []
            if results.is_file():
                with results.open(encoding='utf-8-sig', newline='') as f:
                    metrics = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
            best_row = max(metrics, key=lambda r: float(r.get('metrics/mAP50-95(B)', 0))) if metrics else None
            runs.append(dict(args=str(args), run=str(args.parent), dataset=str(root.resolve()), data_yaml=str(data),
                             train_images=len(members['train']), val_images=len(members['val']),
                             best=str(best), best_exists=best.is_file(), best_sha256=sha256(best) if best.is_file() else None,
                             epochs_completed=len(metrics), best_csv_row=best_row,
                             class_names=dc.get('names'), members={s: list(map(str, v)) for s, v in members.items()}))
    return sorted(runs, key=lambda r: r['train_images'])


def latest_weight():
    runs = [r for r in find_runs() if r['best_exists']]
    if not runs:
        raise FileNotFoundError('No trained GoldenSpatulaAI best.pt found. Pass --weights explicitly.')
    return Path(runs[-1]['best'])
