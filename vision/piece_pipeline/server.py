"""Loopback-only local detection demo + manual identity review, standard-library HTTP."""
import argparse
import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import threading
from urllib.parse import unquote, urlsplit
import uuid

from PIL import Image

from .common import DEFAULT_OUTPUT, PROJECT, read_json, write_json
from .detect import load_detector, run_detection
from .identity import catalog, events, export_classification, save_review
from vision.auto_identity.catalog import OUTPUT as IDENTITY_OUTPUT
from vision.auto_identity.recognize import annotate_run

DETECTION_LOCK = threading.Lock()


def make_handler(root, weights=None, device='cpu'):
    root = Path(root).resolve()
    detector = None

    class Handler(BaseHTTPRequestHandler):
        def json_response(self, data, status=200):
            body = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def state(self):
            runs = []
            for p in sorted((root / 'detections').glob('*/detections.json'), reverse=True):
                d = read_json(p)
                rel = p.parent.relative_to(root).as_posix()
                d['preview_url'] = '/files/' + rel + '/preview.jpg'
                d['source_url'] = '/files/' + rel + '/source.png'
                d['contact_sheet_url'] = '/files/' + rel + '/crops_contact_sheet.jpg'
                if (p.parent / 'identity_preview.jpg').is_file():
                    d['identity_preview_url'] = '/files/' + rel + '/identity_preview.jpg'
                diagnostics = sorted((root / 'identity_diagnostics' / d['run_id']).glob('*/index.html'))
                if diagnostics:
                    d['identity_diagnostics_url'] = '/files/' + diagnostics[-1].relative_to(root).as_posix()
                for slot in d.get('automatic_identity', {}).get('shop', {}).get('results', []):
                    slot['crop_url'] = '/files/' + rel + '/' + slot['crop']
                for r in d['records']:
                    r['crop_url'] = '/files/' + rel + '/' + r['crop']
                runs.append(d)
            summary_path = root / 'audit/summary.json'
            if not summary_path.is_file():
                summary_path = DEFAULT_OUTPUT / 'audit/summary.json'
            summary = read_json(summary_path) if summary_path.is_file() else {}
            # UI needs counts, not thousands of physical dataset member paths.
            summary['runs'] = [{k: v for k, v in r.items() if k != 'members'} for r in summary.get('runs', [])]
            reviews = {e['crop_id']: e for e in events(root)}
            samples = []
            for r in summary.get('runs', [])[-1:]:
                manifest = Path(r['dataset']) / 'manifest.csv'
                import csv
                if manifest.is_file():
                    with manifest.open(encoding='utf-8-sig', newline='') as f:
                        rows = list(csv.DictReader(f))
                    samples = [dict(id=x['id'], path=x['image']) for x in rows if x['split'] == 'val'][:5]
            # Explicit read-only, already available real samples. No source path supplied by clients.
            real = [PROJECT.parent / 'jcc 截图/VideoRecords/frames_7/frame_00001.jpg',
                    PROJECT / 'data/raw/screenshots/member-b/mumu-captures/MuMu-20261020-000138-645.png']
            samples = [dict(id=p.name, path=str(p)) for p in real if p.is_file()] + samples
            ready = (IDENTITY_OUTPUT / 'hero_database.json').is_file() and (IDENTITY_OUTPUT / 'shop_features.npz').is_file()
            return dict(runs=runs, audit=summary, reviews=reviews, catalog=catalog(), samples=samples,
                        classifier=dict(status='experimental', mode='shop_sift_and_3d_onnx') if ready else None,
                        host='127.0.0.1', identity_status='automatic_experimental' if ready else '身份待识别',
                        api_version='auto_identity_v1', automatic_identity_available=ready)

        def do_GET(self):
            try:
                path = unquote(urlsplit(self.path).path)
                if path == '/api/state':
                    return self.json_response(self.state())
                if path == '/':
                    file = PROJECT / 'vision/auto_identity/web/index.html'
                elif path in ('/review', '/audit', '/legacy'):
                    file = Path(__file__).parent / 'web/index.html'
                elif path.startswith('/files/'):
                    file = (root / path[len('/files/'):]).resolve()
                    if not file.is_relative_to(root):
                        return self.json_response(dict(error='Forbidden path'), 403)
                else:
                    return self.json_response(dict(error='Not found'), 404)
                if not file.is_file():
                    return self.json_response(dict(error='Not found'), 404)
                body = file.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(file)[0] or 'application/octet-stream')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
            except (OSError, ValueError) as e:
                self.json_response(dict(error=str(e)), 400)

        def do_POST(self):
            nonlocal detector
            try:
                # Reject cross-origin writes and DNS rebinding; there is no CORS permission.
                host = self.headers.get('Host', '')
                origin = self.headers.get('Origin')
                if host.split(':')[0] not in {'127.0.0.1', 'localhost'} or (origin and origin != 'http://' + host):
                    return self.json_response(dict(error='Local same-origin requests only'), 403)
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 28 * 1024 * 1024:
                    return self.json_response(dict(error='Request size must be 1 byte–28 MB'), 413)
                payload = json.loads(self.rfile.read(length))
                if self.path == '/api/detect':
                    if 'image_base64' in payload:
                        raw = base64.b64decode(payload['image_base64'].split(',')[-1], validate=True)
                        if len(raw) > 20 * 1024 * 1024:
                            raise ValueError('Image exceeds 20 MB')
                        with Image.open(BytesIO(raw)) as im:
                            im.load()
                            extension = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp', 'BMP': '.bmp'}.get(im.format, '.img')
                        path = root / 'uploads' / (uuid.uuid4().hex + extension)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        # Preserve input bytes so re-uploaded development frames retain their group by SHA256.
                        path.write_bytes(raw)
                    else:
                        allowed = {r['path'] for r in self.state()['samples']}
                        if payload.get('sample') not in allowed:
                            raise ValueError('Choose an offered sample or upload an image')
                        path = Path(payload['sample'])
                    with DETECTION_LOCK:
                        if detector is None:
                            detector = load_detector(weights)
                        data = run_detection(path, root / 'detections', conf=float(payload.get('conf', .25)),
                            device=device, detector=detector, source_group=payload.get('source_group'))
                        if self.state()['automatic_identity_available']:
                            data = annotate_run(data)
                    return self.json_response(dict(run_id=data['run_id'], count=data['count'],
                        named=sum(bool(x.get('hero_id')) for x in data['records'])))
                if self.path == '/api/review':
                    return self.json_response(save_review(root, payload))
                if self.path == '/api/export':
                    return self.json_response(export_classification(root))
                return self.json_response(dict(error='Unknown endpoint'), 404)
            except (ValueError, OSError, KeyError, TypeError) as e:
                self.json_response(dict(error=str(e)), 400)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.json_response(dict(error=f'{type(e).__name__}: {e}'), 500)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=IDENTITY_OUTPUT)
    p.add_argument('--weights', type=Path)
    p.add_argument('--port', type=int, default=8767)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(a.root, a.weights, a.device))
    server.daemon_threads = True
    print(f'GoldenSpatulaAI: http://127.0.0.1:{a.port} (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
