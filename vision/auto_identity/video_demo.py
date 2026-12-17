"""Offline sampled video inference and a loopback, range-enabled video viewer."""
import argparse
import bisect
import hashlib
import json
import mimetypes
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .recognize import find_onnx_python
from vision.piece_pipeline.common import PROJECT


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def associate(frames, interval):
    from scripts.next_stage.temporal_consensus import iou, center_distance
    active = {}; next_id = 1
    for frame in frames:
        now = frame['time']; rows = frame['records']
        active = {k:v for k,v in active.items() if now-v['time'] <= interval*1.6}
        pairs = []
        for index, row in enumerate(rows):
            for tid, track in active.items():
                overlap = iou(row['xyxy'], track['box'])
                distance = center_distance(row['xyxy'], track['box'])
                if overlap >= .25 and distance <= 120:
                    pairs.append((overlap, -distance, index, tid))
        assigned = {}; used = set()
        for _, _, index, tid in sorted(pairs, reverse=True):
            if index not in assigned and tid not in used:
                assigned[index] = tid; used.add(tid)
        for index, row in enumerate(rows):
            tid = assigned.get(index)
            if tid is None:
                tid = next_id; next_id += 1
                active[tid] = dict(history=[], time=now, box=row['xyxy'])
            track = active[tid]
            history = track['history']
            history.append(row['hero_name'] if row['accepted'] else None)
            del history[:-5]
            # Only past and current samples are used; conflicting names clear the lock.
            names = [n for n in history if n]
            winner = max(set(names), key=names.count) if names else None
            recent = history[-3:]
            locked = bool(winner and names.count(winner) >= 2 and winner in recent
                          and all(n in (None, winner) for n in recent))
            row.update(track_id=tid, stable_name=winner if locked else 'unknown',
                       stable=locked, is_ground_truth=False)
            track.update(time=now, box=row['xyxy'])
    return next_id-1


def process(args):
    import cv2
    from vision.piece_pipeline.detect import load_detector, bounded_box
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    config = read(args.model/'model_config.json')
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened(): raise ValueError('Cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count <= 0: raise ValueError('Invalid video metadata')
    duration = count/fps
    meta = dict(source=str(args.video.resolve()), source_bytes=args.video.stat().st_size,
                source_mtime_ns=args.video.stat().st_mtime_ns, fps=fps, duration=duration,
                width=int(cap.get(3)), height=int(cap.get(4)), interval=args.interval,
                model=str(args.model.resolve()), season_compatibility='unverified',
                accuracy_verified=False, mode='offline_sampled_video')
    write(root/'source.json', meta)
    frames_dir = root/'frames'; frames_dir.mkdir(exist_ok=True)
    detector, weights = load_detector(read(Path(config['source_group_root'])/'detection_summary.json')['model'])
    frames = []; start = time.perf_counter()
    limit = min(duration, args.seconds) if args.seconds else duration
    # Sequential decoding avoids thousands of expensive random keyframe seeks.
    step = max(1, round(fps*args.interval)); index = 0
    while index < count and index/fps < limit:
        ok = cap.grab()
        if not ok: break
        if index % step == 0:
            ok, image = cap.retrieve()
            if not ok: raise RuntimeError('Decode failed at frame '+str(index))
            result = detector.predict(image, conf=.25, iou=.6, imgsz=640,
                                      device=args.device, verbose=False)[0]
            records = []
            for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                box = bounded_box(box, meta['width'], meta['height'])
                if box:
                    records.append(dict(id=f'{index}_{len(records)}', xyxy=box, detection_confidence=score))
            file = frames_dir/f'{index:08}.jpg'
            cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(file))
            frames.append(dict(time=index/fps, frame_index=index, image=str(file), records=records))
            if len(frames)%30 == 0:
                print(json.dumps(dict(stage='detect',samples=len(frames),video_seconds=round(index/fps),elapsed=round(time.perf_counter()-start))), flush=True)
        index += 1
    cap.release()
    write(root/'detections.json', frames)
    print('Identity model loading once for all sampled frames...', flush=True)
    request = dict(model_directory=str(args.model.resolve()), tasks=[dict(image=f['image'], records=f['records']) for f in frames])
    with (root/'identity_request.json').open('w', encoding='utf-8') as stream: json.dump(request, stream)
    with (root/'identity_request.json').open('r', encoding='utf-8') as inp, (root/'identities.json').open('w', encoding='utf-8') as out, (root/'identity.stderr.log').open('w', encoding='utf-8') as err:
        proc = subprocess.run([str(find_onnx_python()), '-m', 'vision.auto_identity.pilot_worker'],
                              stdin=inp, stdout=out, stderr=err, cwd=PROJECT,
                              env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    if proc.returncode: raise RuntimeError((root/'identity.stderr.log').read_text(encoding='utf-8')[-2000:])
    identities = read(root/'identities.json')
    for frame, task in zip(frames, identities['tasks']):
        assert len(frame['records']) == len(task['records'])
        for box, prediction in zip(frame['records'], task['records']):
            assert box['id'] == prediction['id']
            box.update(prediction)
        del frame['image']
    tracks = associate(frames, args.interval)
    rows = [r for f in frames for r in f['records']]
    summary = dict(samples=len(frames), detections=len(rows), tracks=tracks,
                   single_frame_named=sum(r['accepted'] for r in rows),
                   stable_named=sum(r['stable'] for r in rows),
                   elapsed_seconds=round(time.perf_counter()-start, 2),
                   measured_accuracy=None, feature_seconds=sum(t['feature_seconds'] for t in identities['tasks']))
    write(root/'results.json', dict(source=meta, summary=summary, frames=frames))
    print(json.dumps(summary), flush=True)


def serve(args):
    root = args.output.resolve(); data = read(root/'results.json')
    video = Path(data['source']['source'])
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path.split('?')[0]
            if route == '/': path = Path(__file__).with_name('video_viewer.html')
            elif route == '/results.json': path = root/'results.json'
            elif route == '/shop_results.json': path = root/'shop_results.json'
            elif route == '/video': path = video
            else: self.send_error(404); return
            size = path.stat().st_size; start = 0; end = size-1
            header = self.headers.get('Range')
            if header:
                match = re.fullmatch(r'bytes=(\d+)-(\d*)', header)
                if not match: self.send_error(416); return
                start = int(match[1]); end = min(int(match[2]), end) if match[2] else end
                if start > end: self.send_error(416); return
            self.send_response(206 if header else 200)
            self.send_header('Content-Type', 'video/mp4' if route == '/video' else mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end-start+1)); self.send_header('Accept-Ranges','bytes')
            if header: self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                with path.open('rb') as stream:
                    stream.seek(start); remaining = end-start+1
                    while remaining:
                        chunk = stream.read(min(1024*1024, remaining))
                        if not chunk: break
                        self.wfile.write(chunk); remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError): pass
    print(f'http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['process','serve'])
    p.add_argument('--video',type=Path,default=Path(r'D:\创新实践课程\jcc 截图\VideoRecords\金铲铲之战(11).mp4'))
    p.add_argument('--model',type=Path,default=PROJECT/'artifacts/identity_optimized_20261117_v5')
    p.add_argument('--output',type=Path,default=PROJECT/'artifacts/video11_20261130')
    p.add_argument('--interval',type=float,default=8)
    p.add_argument('--seconds',type=float)
    p.add_argument('--device',default='0'); p.add_argument('--port',type=int,default=8773)
    a = p.parse_args()
    if a.interval <= 0: p.error('interval must be positive')
    (process if a.action == 'process' else serve)(a)
