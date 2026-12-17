"""Loopback-only live viewer. Capture is read-only; no game input is sent."""
import argparse
import copy
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

from .core import DEFAULT_ADB, DEFAULT_LINEAR_CLASSIFIER, DEFAULT_MODEL, PROJECT, Engine, capture, validate_profile
from .recommend import Lineups


def retain_results(previous, current, lineups):
    """Keep recognized identities for this run until the next explicit start."""
    if not previous:
        return current
    for key in ('champions', 'items'):
        current[key] = {**previous.get(key, {}), **current.get(key, {})}
    for key in ('pieces', 'equipment'):
        old = [r for r in previous.get(key, []) if r.get('stable')]
        fresh = [r for r in current.get(key, []) if r.get('stable')]
        def identity(r):
            return r.get('slot') if key == 'equipment' else (r.get('region'), r.get('stable_name'))
        replaced = {identity(r) for r in fresh}
        current[key] = fresh + [r for r in old if identity(r) not in replaced]
    old_shop = {r['slot_index']:r for r in previous.get('shop', {}).get('results', []) if r.get('accepted')}
    new_shop = current.get('shop', {})
    for row in new_shop.get('results', []):
        if row.get('accepted'): old_shop[row['slot_index']] = row
    if old_shop:
        current['shop'] = dict(new_shop, status='ok', results=list(old_shop.values()))
    current['recommendations'] = lineups.recommend(current)
    current['retained_until_next_start'] = True
    return current


class Live:
    def __init__(self, args):
        self.args=args; self.lock=threading.RLock(); self.enabled=False; self.generation=0
        self.profile=json.loads(Path(args.profile).read_text(encoding='utf-8'))
        validate_profile(self.profile)
        self.root=PROJECT/'artifacts/mumu_live_20261202'; self.root.mkdir(exist_ok=True)
        self.jpeg=b''; self.result=None; self.error=None; self.updated=None; self.ready=False
        self.engine=None; self.seq=0; self.finished=threading.Event()
        self.lineups=Lineups()

    def state(self):
        with self.lock:
            return dict(api_version='mumu_live_v1',ready=self.ready,enabled=self.enabled,
                        error=self.error,updated=self.updated,sequence=self.seq,
                        stale=self.updated is None or time.time()-self.updated>5,
                        profile=self.profile,result=self.result)

    def worker(self):
        # Capture stays available even if a model cannot load.
        while not self.finished.is_set():
            started=time.perf_counter()
            try:
                image=capture(self.args.adb,self.args.serial)
                stream=BytesIO(); image.save(stream,format='JPEG',quality=85)
                captured_at=time.time()
                with self.lock:
                    enabled=self.enabled; generation=self.generation; profile=copy.deepcopy(self.profile)
                result=None
                if enabled:
                    if self.engine is None:
                        clf_path=None if getattr(self.args,'disable_linear_classifier',False) else getattr(self.args,'linear_classifier',DEFAULT_LINEAR_CLASSIFIER)
                        engine=Engine(self.args.model,self.args.device,linear_classifier=clf_path)
                        (self.root/'model_provenance.json').write_text(json.dumps(dict(
                            identity_model=str(engine.model),detector=str(engine.weights),
                            linear_classifier=dict(enabled=engine.linear_classifier is not None,
                                                   path=engine.linear_classifier['path'] if engine.linear_classifier else None,
                                                   sha256=engine.linear_classifier['sha256'] if engine.linear_classifier else None),
                            equipment=engine.equipment.provenance),ensure_ascii=False,indent=2),encoding='utf-8')
                        self.engine=engine
                    if generation!=getattr(self,'engine_generation',None):
                        self.engine.reset(); self.engine_generation=generation
                    result=self.engine.process(image,profile,self.root/'current.png')
                    result['capture_to_result_seconds']=round(time.perf_counter()-started,3)
                    result['captured_at']=captured_at
                with self.lock:
                    self.ready=True; self.error=None
                    if generation==self.generation:
                        if result is not None:
                            self.result=retain_results(self.result,result,self.lineups)
                        if enabled or self.result is None:
                            self.jpeg=stream.getvalue()
                        self.updated=captured_at; self.seq+=1
            except Exception as exc:
                with self.lock:
                    self.error=f'{type(exc).__name__}: {exc}'
                    self.generation+=1
            self.finished.wait(max(.05,self.args.interval-(time.perf_counter()-started)))

    def control(self,payload):
        with self.lock:
            action=payload.get('action')
            if action=='recommend':
                champions=payload.get('champion_ids',[]); items=payload.get('item_ids',[])
                if not isinstance(champions,list) or not isinstance(items,list) or len(champions)>100 or len(items)>100:
                    raise ValueError('英雄和装备列表格式无效')
                result=self.result or {}
                report=self.lineups.recommend(result or {},champions,items)
                report['sequence']=self.seq
                return report
            if action=='start':
                if payload.get('own_preparation_view') is not True or payload.get('season_matches') is not True:
                    raise ValueError('请先确认当前是自己的备战棋盘，并确认赛季为 S18 自然之力')
                self.enabled=True
                self.result=None
            elif action=='pause': self.enabled=False
            elif action=='profile':
                profile=validate_profile(payload['profile'])
                self.profile=profile; self.enabled=False
                (self.root/'calibrated_profile.json').write_text(json.dumps(profile,ensure_ascii=False,indent=2),encoding='utf-8')
            elif action=='snapshot':
                if not self.jpeg: raise ValueError('No captured frame yet')
                stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
                (self.root/f'snapshot_{stamp}.jpg').write_bytes(self.jpeg)
                (self.root/f'snapshot_{stamp}.json').write_text(json.dumps(self.state(),ensure_ascii=False,indent=2),encoding='utf-8')
                return dict(saved=stamp)
            else: raise ValueError('Unknown action')
            self.generation+=1
            return dict(ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb',type=Path,default=DEFAULT_ADB)
    p.add_argument('--serial',default='127.0.0.1:16384')
    p.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--linear-classifier',type=Path,default=DEFAULT_LINEAR_CLASSIFIER)
    p.add_argument('--disable-linear-classifier',action='store_true')
    p.add_argument('--profile',type=Path,default=Path(__file__).with_name('profile.json'))
    p.add_argument('--device',default='0'); p.add_argument('--port',type=int,default=8783)
    p.add_argument('--interval',type=float,default=1)
    args=p.parse_args()
    if not .2<=args.interval<=60: p.error('interval must be between .2 and 60 seconds')
    live=Live(args)
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,body,mime='application/json; charset=utf-8'):
            if not isinstance(body,bytes): body=json.dumps(body,ensure_ascii=False).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.end_headers()
            self.wfile.write(body)

        def local(self):
            return self.headers.get('Host') in (f'127.0.0.1:{args.port}',f'localhost:{args.port}')

        def do_GET(self):
            if not self.local(): return self.reply(403,dict(error='Local host only'))
            route=self.path.split('?')[0]
            if route=='/': return self.reply(200,Path(__file__).with_name('viewer.html').read_bytes(),'text/html; charset=utf-8')
            if route=='/api/state': return self.reply(200,live.state())
            if route=='/api/catalog': return self.reply(200,live.lineups.catalog())
            if route=='/frame.jpg':
                with live.lock: jpeg=live.jpeg
                return self.reply(200,jpeg,'image/jpeg') if jpeg else self.reply(503,dict(error='Waiting for MuMu frame'))
            self.reply(404,dict(error='Not found'))

        def do_POST(self):
            if not self.local() or self.headers.get('Origin') not in (
                    f'http://127.0.0.1:{args.port}',f'http://localhost:{args.port}'):
                return self.reply(403,dict(error='Local same-origin only'))
            if self.path!='/api/control': return self.reply(404,dict(error='Not found'))
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16384: raise ValueError('Invalid request size')
                payload=json.loads(self.rfile.read(length)); result=live.control(payload)
                self.reply(200,result)
            except (ValueError,KeyError,TypeError) as exc: self.reply(400,dict(error=str(exc)))

        def log_message(self,*args): pass
    threading.Thread(target=live.worker,daemon=True).start()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'MuMu live viewer: http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    finally: live.finished.set(); server.server_close()


if __name__=='__main__': main()
