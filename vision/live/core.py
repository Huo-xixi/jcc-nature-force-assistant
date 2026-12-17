"""Read-only ADB capture and persistent local models.

Equipment embedding protocol adapted from TFT Copilot contributors under
PolyForm Noncommercial 1.0.0. See ../auto_identity/THIRD_PARTY_NOTICES.md.
"""
import importlib.util
import json
import subprocess
import time
from collections import Counter, deque
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from vision.auto_identity.pilot_worker import load_linear_classifier, load_runtime, run
from vision.piece_pipeline.common import PROJECT, sha256
from vision.piece_pipeline.detect import load_detector, bounded_box
from vision.auto_identity.video_demo import associate
from vision.auto_identity.recognize import recognize_shop
from vision.auto_identity.catalog import OUTPUT as SHOP_OUTPUT
from .recommend import Lineups

UPSTREAM = PROJECT.parent / 'TFT-Copilot-Test'
DEFAULT_MODEL = PROJECT / 'artifacts/identity_capture11_20261130_full_v2'
DEFAULT_LINEAR_CLASSIFIER = PROJECT / 'deliverables/分类器实验成果_20261203/linear_classifier_full_v2_38cls.npz'
DEFAULT_ADB = Path('D:/Program Files/Netease/MuMu/nx_main/adb.exe')
DETECTION_PARAMETERS = dict(conf=.25, iou=.6, imgsz=640)


class PieceStable:
    """Reuse capture11 video consensus; keep only five recent observations per region."""
    def __init__(self):
        self.frames = {'board': deque(maxlen=5), 'bench': deque(maxlen=5)}
        self.sequence = 0

    def update(self, rows):
        self.sequence += 1
        for key, frames in self.frames.items():
            frames.append(dict(time=self.sequence, records=[r for r in rows if r['region']==key]))
            associate(list(frames), interval=1)
        return rows


def capture(adb, serial):
    result = subprocess.run([str(adb), '-s', serial, 'exec-out', 'screencap', '-p'],
                            capture_output=True, timeout=12, creationflags=0x08000000)
    if result.returncode and serial.startswith('127.0.0.1:'):
        # MuMu restarts remove its TCP serial from the ADB server. Re-register
        # only the configured local endpoint, then retry the read-only capture.
        subprocess.run([str(adb), 'connect', serial], capture_output=True,
                       timeout=4, creationflags=0x08000000)
        result = subprocess.run([str(adb), '-s', serial, 'exec-out', 'screencap', '-p'],
                                capture_output=True, timeout=12, creationflags=0x08000000)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace')[-500:])
    with Image.open(BytesIO(result.stdout)) as image:
        image.load()
        return image.convert('RGB')


def validate_profile(p):
    if p['size'] not in ([1920, 1080], [1920, 1092]):
        raise ValueError('Only calibrated 1920x1080 or 1920x1092 frames are supported')
    w, h = p['size']
    for key in ('board', 'bench'):
        x1, y1, x2, y2 = p[key]
        if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
            raise ValueError('Invalid '+key+' region')
    g = p['equipment']
    x, y = g['origin']; s = g['slot']; pitch = g['pitch']
    if not (1 <= g['cols'] <= 2 and 1 <= g['rows'] <= 10 and 12 <= s <= 100
            and s <= pitch <= 150 and 0 <= g['pad'] < s/2
            and 0 <= x and 0 <= y and x+(g['cols']-1)*pitch+s <= w
            and y+(g['rows']-1)*pitch+s <= h):
        raise ValueError('Invalid equipment grid')
    return p


def region(box, profile):
    x, y = (box[0]+box[2])/2, box[3]
    for key in ('bench', 'board'):
        a,b,c,d = profile[key]
        if a <= x < c and b <= y < d:
            return key
    return None


class Equipment:
    def __init__(self, root=UPSTREAM):
        ref = root/'data/vision_dataset/s18-equipment-v4/reference/hud-icons'
        paths = sorted(ref.glob('*.png'))
        consumables = sorted((root/'vision/hud/ref_consumables').glob('*.png'))
        if not paths:
            raise FileNotFoundError('Equipment reference library missing: '+str(ref))
        self.names = [p.stem for p in paths+consumables]
        self.consumable = [False]*len(paths)+[True]*len(consumables)
        spec = importlib.util.spec_from_file_location('live_item_names', root/'vision/hud/item_names.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.cn = module.build_item_cn(root)
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
        model_path = root/'vision/onnx/bench_feat.onnx'
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
        self.refs = self.embed([Image.open(p).convert('RGB').resize((32,32)) for p in paths+consumables])
        self.provenance = dict(model=str(model_path), model_sha256=sha256(model_path),
                               references=len(paths), consumables=len(consumables),
                               reference_sha256={p.name:sha256(p) for p in paths+consumables})

    def embed(self, images):
        arrays=[]
        for im in images:
            a=cv2.resize(np.asarray(im), (64,64)).astype(np.float32).transpose(2,0,1)/255
            arrays.append((a-np.array([.485,.456,.406],np.float32)[:,None,None]) /
                          np.array([.229,.224,.225],np.float32)[:,None,None])
        if not arrays: return np.empty((0,512),np.float32)
        z=self.session.run(None,{self.session.get_inputs()[0].name:np.stack(arrays)})[0]
        return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)

    def recognize(self, image, grid):
        x,y=grid['origin']; size=grid['slot']; pitch=grid['pitch']; pad=grid['pad']
        slots=[]; crops=[]
        # Locate the visible gold equipment borders instead of assuming a fixed
        # origin/spacing. Restrict the search to the left inventory strip.
        hsv=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2HSV)
        mask=cv2.inRange(hsv,np.array([12,50,65]),np.array([42,255,255]))
        mask[:,min(200,max(120,x+grid['cols']*pitch+20)):]=0
        mask[:90]=0; mask[min(image.height,850):]=0
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        boxes=[]
        for contour in contours:
            a,b,w,h=cv2.boundingRect(contour)
            if not (35<=w<=90 and 35<=h<=90 and .85<=w/h<=1.15): continue
            # A true slot frame contains gold along all four edges.
            m=mask[b:b+h,a:a+w]>0
            if sum(v>=.18 for v in (m[:3].mean(),m[-3:].mean(),m[:,:3].mean(),m[:,-3:].mean()))<3: continue
            boxes.append([a,b,a+w,b+h])
        unique=[]
        for box in sorted(boxes,key=lambda q:-(q[2]-q[0])*(q[3]-q[1])):
            if not any(abs((box[0]+box[2]-q[0]-q[2])/2)<20 and abs((box[1]+box[3]-q[1]-q[3])/2)<20 for q in unique): unique.append(box)
        detected=sorted(unique,key=lambda q:(round(q[0]/70),q[1]))
        if detected:
            for i,box in enumerate(detected):
                a,b,c,d=box; slots.append(dict(slot=f'auto:{round(a/30)}:{round(b/30)}',col=0,row=i,xyxy=box,occupied=True,item_id=None,name='unknown',accepted=False,localization='gold_border'))
                for ratio in (.10,.16,.22):
                    p=round(min(c-a,d-b)*ratio);crops.append(image.crop((a+p,b+p,c-p,d-p)))
        else:
            return []
        embeddings=self.embed(crops)
        for i,slot in enumerate(slots):
            sims=self.refs@embeddings[i*3:i*3+3].T
            tops=sims.argmax(axis=0); votes=Counter(tops.tolist());j,n=votes.most_common(1)[0]
            supporting=[v for v in range(3) if tops[v]==j]
            scores=[]; margins=[]
            for v in supporting:
                order=np.argsort(sims[:,v])[::-1];scores.append(float(sims[j,v]));margins.append(float(sims[j,v]-sims[order[1],v]))
            ok=n>=2 and sum(s>=.70 and m>=.035 for s,m in zip(scores,margins))>=2
            iid=self.names[j]
            slot.update(accepted=bool(ok),score=max(scores),margin=min(margins),agreeing_views=n,
                        candidate=self.cn.get(iid,iid),consumable=bool(ok and self.consumable[j]),
                        item_id=iid if ok and not self.consumable[j] else None,
                        name=self.cn.get(iid,iid) if ok else 'unknown')
        return slots

    def recognize_fixed_legacy(self, image, grid):
        """Previous matcher retained for reproducible comparison."""
        x,y=grid['origin']; size=grid['slot']; pitch=grid['pitch']; pad=grid['pad']
        slots=[]; crops=[]
        for col in range(grid['cols']):
            for row in range(grid['rows']):
                a,b=x+col*pitch,y+row*pitch
                box=[a,b,a+size,b+size]
                crop=image.crop((a+pad,b+pad,a+size-pad,b+size-pad))
                arr=np.asarray(crop)
                occupied=bool(arr.mean()>=28 and arr.std()>=12)
                slots.append(dict(slot=f'{col}:{row}',col=col,row=row,xyxy=box,occupied=occupied,
                                  item_id=None,name='unknown' if occupied else 'empty',accepted=False))
                if occupied: crops.append(crop)
        embeddings=self.embed(crops); i=0
        for slot in slots:
            if not slot['occupied']: continue
            s=self.refs@embeddings[i]; i+=1
            order=np.argsort(s)[::-1]; j=int(order[0]); margin=float(s[j]-s[order[1]])
            ok=bool(s[j]>=.75 and margin>=.04)
            iid=self.names[j]
            slot.update(accepted=ok,score=float(s[j]),margin=margin,
                        candidate=self.cn.get(iid,iid),consumable=bool(ok and self.consumable[j]),
                        item_id=iid if ok and not self.consumable[j] else None,
                        name=self.cn.get(iid,iid) if ok else 'unknown')
        return slots


class Stable:
    """Require three consecutive spatially matched observations; never retain absent items."""
    def __init__(self): self.tracks=[]; self.next_id=1

    def update(self, rows, kind):
        remaining=list(self.tracks); current=[]
        for row in rows:
            match=None
            if kind=='equipment':
                match=next((t for t in remaining if t['key']==row['slot']),None)
            else:
                def overlap(t):
                    a=t['box']; b=row['xyxy']
                    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
                candidates=[t for t in remaining if t['key']==row['region'] and overlap(t)>.4]
                match=max(candidates,key=overlap) if candidates else None
            if match: remaining.remove(match)
            else:
                match=dict(id=self.next_id,key=row.get('slot',row.get('region')),history=deque(maxlen=3))
                self.next_id+=1
            name=row.get('name',row.get('hero_name')) if row['accepted'] else None
            match['history'].append(name); match['box']=row['xyxy']
            stable=len(match['history'])==3 and name is not None and all(n==name for n in match['history'])
            row.update(track_id=match['id'],stable=stable,stable_name=name if stable else 'unknown')
            current.append(match)
        self.tracks=current
        return rows


class Engine:
    def __init__(self, model=DEFAULT_MODEL, device='0', linear_classifier=DEFAULT_LINEAR_CLASSIFIER):
        self.model=Path(model); self.device=device
        self.runtime=load_runtime(self.model)
        self.linear_classifier=None
        if linear_classifier is not None and Path(linear_classifier).is_file():
            self.linear_classifier=load_linear_classifier(linear_classifier,self.runtime[1]['classes'])
        config=self.runtime[0]
        summary=json.loads((Path(config['source_group_root'])/'detection_summary.json').read_text(encoding='utf-8'))
        self.detector,self.weights=load_detector(summary['model'])
        self.equipment=Equipment()
        self.shop_database=json.loads((SHOP_OUTPUT/'hero_database.json').read_text(encoding='utf-8-sig'))
        self.lineups=Lineups()
        self.pieces=PieceStable(); self.items=Stable()

    def reset(self): self.pieces=PieceStable(); self.items=Stable()

    def process(self,image,profile,frame_path):
        start=time.perf_counter()
        if list(image.size)!=profile['size']: raise ValueError('Frame size differs from calibrated profile')
        image.save(frame_path)
        det_start=time.perf_counter()
        det=self.detector.predict(image,**DETECTION_PARAMETERS,device=self.device,verbose=False)[0]
        det_seconds=round(time.perf_counter()-det_start,4)
        rows=[]
        for raw,conf in zip(det.boxes.xyxy.cpu().tolist(),det.boxes.conf.cpu().tolist()):
            box=bounded_box(raw,*image.size)
            loc=region(box,profile) if box else None
            if loc: rows.append(dict(id=str(len(rows)),xyxy=box,region=loc,detection_confidence=conf))
        pred=run(dict(model_directory=str(self.model),tasks=[dict(image=str(frame_path),records=rows)]),
                 self.runtime,linear_classifier=self.linear_classifier)
        task_info=pred['tasks'][0]
        for r,p in zip(rows,task_info['records']):
            r.update(p)
        rows=self.pieces.update(rows)
        eq_start=time.perf_counter()
        equipment=self.items.update(self.equipment.recognize(image,profile['equipment']),'equipment')
        eq_seconds=round(time.perf_counter()-eq_start,4)
        shop_start=time.perf_counter()
        try:
            shop=recognize_shop(image,self.shop_database)
        except (OSError,ValueError,KeyError,IndexError,cv2.error) as exc:
            shop=dict(status='error',results=[],reason=str(exc))
        shop['elapsed_seconds']=round(time.perf_counter()-shop_start,3)
        clf_meta=None
        if self.linear_classifier is not None:
            clf_meta=dict(enabled=True,path=self.linear_classifier['path'],sha256=self.linear_classifier['sha256'],
                          prob_threshold=self.linear_classifier['prob_threshold'],
                          cosine_threshold=self.linear_classifier['cosine_threshold'])
        else:
            clf_meta=dict(enabled=False)
        result=dict(pieces=rows,equipment=equipment,shop=shop,
                    champions=dict(Counter(r['stable_name'] for r in rows if r['stable'])),
                    items=dict(Counter(r['stable_name'] for r in equipment if r['stable'] and not r.get('consumable'))),
                    inference_seconds=round(time.perf_counter()-start,3),
                    timing_breakdown=dict(detector_seconds=det_seconds,
                                          identity_feature_seconds=round(task_info['feature_seconds'],4),
                                          identity_classifier_seconds=round(task_info.get('classifier_seconds',0.0),5),
                                          identity_total_seconds=round(task_info['total_seconds'],4),
                                          equipment_seconds=eq_seconds,
                                          shop_seconds=shop['elapsed_seconds']),
                    accuracy_verified=False,
                    ownership='user_confirmed_preparation_view_geometry',model=str(self.model),
                    parameters=dict(detection=DETECTION_PARAMETERS,identity=self.runtime[0]['threshold'],
                                    linear_classifier=clf_meta,
                                    query_views=None if self.linear_classifier is not None else self.runtime[0].get('query_views'),
                                    temporal='capture11_video_associate',extra_score_threshold=None))
        result['recommendations']=self.lineups.recommend(result)
        return result
