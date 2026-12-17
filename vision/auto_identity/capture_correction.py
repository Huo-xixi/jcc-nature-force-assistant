"""Local correction workbench for the fixed capture 11/12 evaluation output."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import threading
from urllib.parse import unquote, urlsplit
import uuid

from PIL import Image

from vision.piece_pipeline.common import PROJECT, read_json, sha256


DATA = PROJECT / 'artifacts/captures11_12_test_20261126_v1'
REVIEWS = PROJECT / 'artifacts/captures11_12_corrections_20261126_v1'
WEB = PROJECT / 'frontend/capture-correction'
SCHEMA = 1


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Conflict(ValueError):
    pass


class CorrectionStore:
    def __init__(self, directory=REVIEWS, data=DATA):
        self.directory, self.data = Path(directory).resolve(), Path(data).resolve()
        if self.directory == self.data or self.directory.is_relative_to(self.data):
            raise ValueError('Corrections must be stored outside the frozen test package')
        self.lock = threading.RLock()
        self.frames, self.records, self.images, self.crops = {}, {}, {}, {}
        manifest = read_json(self.data/'test_manifest.json')
        provenance = dict(manifest=sha256(self.data/'test_manifest.json'),
                          model=sha256(self.data/'frozen_model.json'), outputs={})
        self.captures = []
        for group in ('capture11', 'capture12'):
            folder = self.data/'frozen'/group
            payload = read_json(folder/'results.json')
            provenance['outputs'][group] = sha256(folder/'results.json')
            self.captures.append(payload['summary'])
            for item in payload['frames']:
                fid = group + '_' + Path(item['name']).stem
                image = (folder/item['original']).resolve()
                self.check_media_path(image)
                with Image.open(image) as im:
                    width, height = im.size
                frame = dict(id=fid, capture=group, name=item['name'], width=width, height=height,
                             source=item['source'], source_sha256=item['source_sha256'],
                             image_url='/api/image/'+fid, record_ids=[])
                self.images[fid] = image
                for record in item['records']:
                    rid = record['id']
                    if rid in self.records:
                        raise ValueError('Duplicate prediction ID')
                    crop = (folder/record['crop']).resolve()
                    self.check_media_path(crop)
                    row = dict(record, frame_id=fid, capture=group, frame_name=frame['name'],
                               crop_url='/api/crop/'+rid, manual=False)
                    row.pop('crop', None)
                    self.records[rid] = row
                    self.crops[rid] = crop
                    frame['record_ids'].append(rid)
                self.frames[fid] = frame
        self.dataset_id = hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()[:24]
        self.provenance = provenance
        self.catalog = sorted({c['name'] for c in read_json(PROJECT/'vision/shop_manifest.json')['champions']})
        findings = read_json(self.data/'visual_findings.json')
        self.findings = {}
        for finding in findings:
            for evidence in finding['evidence']:
                fid = finding['capture'] + '_' + Path(evidence['frame']).stem
                row = next(r for r in self.records.values() if r['frame_id']==fid and r['number']==evidence['number'])
                self.findings[row['id']] = finding['observation']
        self.state_path = self.directory/'corrections.json'
        self.events_path = self.directory/'events.jsonl'
        self.current = dict(schema_version=SCHEMA,dataset_id=self.dataset_id,revision=0,updated_utc=None,reviews={},frames={})
        if self.state_path.exists():
            self.current = read_json(self.state_path)
            self.validate_state(self.current)
        if self.events_path.exists():
            lines = self.events_path.read_text(encoding='utf-8').splitlines()
            for index,line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    # A torn final write has not committed; preserve it separately before repair.
                    if index != len(lines)-1:
                        raise ValueError('Correction journal is damaged')
                    atomic_json(self.directory/'recovered_incomplete_event.json',dict(line=line,utc=now()))
                    self.events_path.write_text('\n'.join(lines[:index])+'\n',encoding='utf-8')
                    break
                if event['dataset_id'] != self.dataset_id:
                    raise ValueError('Correction journal belongs to another dataset')
                if event['revision'] > self.current['revision']:
                    if event['revision'] != self.current['revision']+1:
                        raise ValueError('Correction journal revision gap')
                    self.apply_event(self.current,event)
            self.validate_state(self.current)
        self.directory.mkdir(parents=True,exist_ok=True)
        atomic_json(self.state_path,self.current)
        atomic_json(self.directory/'dataset_provenance.json',dict(dataset_id=self.dataset_id,**provenance))

    @staticmethod
    def check_media_path(path):
        if not path.is_relative_to((PROJECT/'artifacts').resolve()) or not path.is_file():
            raise ValueError('Missing or invalid frozen media path')

    def frame_records(self, fid, state=None):
        state = self.current if state is None else state
        result = list(self.frames[fid]['record_ids'])
        result.extend(rid for rid,r in state['reviews'].items() if r.get('manual') and r['frame_id']==fid)
        return result

    def base_record(self,rid,state=None):
        if rid in self.records:
            return self.records[rid]
        state = self.current if state is None else state
        review = state['reviews'].get(rid)
        if not review or not review.get('manual'):
            raise ValueError('未找到这个检测框')
        f = self.frames[review['frame_id']]
        return dict(id=rid,frame_id=f['id'],capture=f['capture'],frame_name=f['name'],number=review['number'],
                    xyxy=review['xyxy'],hero_name='unknown',candidate_name='',accepted=False,score=0,
                    margin=0,reference_similarity=0,detection_confidence=0,manual=True,crop_url='/api/crop/'+rid)

    def validate_review(self,rid,value,state):
        if not isinstance(value,dict):
            raise ValueError('纠错记录格式错误')
        fid = value.get('frame_id')
        if fid not in self.frames:
            raise ValueError('未找到对应截图')
        manual = value.get('manual',False)
        if type(manual) is not bool:
            raise ValueError('人工新增标志格式错误')
        if manual:
            if not rid.startswith('manual_') or len(rid)!=39 or any(c not in '0123456789abcdef' for c in rid[7:]):
                raise ValueError('新增框编号格式错误')
            if rid in self.records or type(value.get('number')) is not int or not 1<=value['number']<=10000:
                raise ValueError('新增框编号无效')
            base = dict(accepted=False,hero_name='unknown')
        else:
            if rid not in self.records or self.records[rid]['frame_id'] != fid:
                raise ValueError('检测框与截图不匹配')
            base = self.records[rid]
        box = value.get('xyxy')
        if not isinstance(box,list) or len(box)!=4 or any(type(x) is not int for x in box):
            raise ValueError('坐标需要四个整数')
        x1,y1,x2,y2=box;f=self.frames[fid]
        if not 0<=x1<x2<=f['width'] or not 0<=y1<y2<=f['height']:
            raise ValueError('框坐标超出图片或宽高不是正数')
        status = value.get('status')
        if status not in {'pending','confirmed','corrected','uncertain','excluded'}:
            raise ValueError('审核状态无效')
        name = value.get('name','')
        if not isinstance(name,str) or len(name)>60 or any(ord(c)<32 for c in name):
            raise ValueError('英雄名称格式错误')
        if status in {'confirmed','corrected'}:
            if not name.strip() or name.strip().lower() in {'unknown','未知','无法确认'}:
                raise ValueError('请填写明确的英雄名称；不确定时选择“无法确认”')
            wanted = 'confirmed' if base['accepted'] and name==base['hero_name'] else 'corrected'
            if status != wanted:
                raise ValueError('身份确认状态与原始预测不一致')
        elif name:
            raise ValueError('该状态不应包含英雄身份标签')
        if type(value.get('box_approved',False)) is not bool:
            raise ValueError('框确认标志格式错误')
        if status=='excluded' and value.get('box_approved'):
            raise ValueError('非英雄目标不能批准为英雄框')
        note=value.get('note','');reason=value.get('exclusion_reason','')
        if not isinstance(note,str) or len(note)>2000 or not isinstance(reason,str) or len(reason)>120:
            raise ValueError('备注或排除原因过长')
        if status=='excluded' and not reason.strip():
            raise ValueError('请选择误检或非英雄原因')
        return value

    def validate_state(self,state):
        if not isinstance(state,dict) or state.get('schema_version')!=SCHEMA or state.get('dataset_id')!=self.dataset_id:
            raise ValueError('备份与当前第11、12次测试数据不匹配')
        if type(state.get('revision')) is not int or state['revision']<0:
            raise ValueError('备份版本格式错误')
        if not isinstance(state.get('reviews'),dict) or not isinstance(state.get('frames'),dict):
            raise ValueError('备份缺少纠错记录')
        if len(state['reviews'])>30000:
            raise ValueError('备份记录数异常')
        numbers={}
        for rid,value in state['reviews'].items():
            self.validate_review(rid,value,state)
            if value.get('manual'):
                fid=value['frame_id'];key=(fid,value['number'])
                if key in numbers or value['number'] in {self.records[r]['number'] for r in self.frames[fid]['record_ids']}:
                    raise ValueError('新增框的显示编号重复')
                numbers[key]=rid
        for fid,value in state['frames'].items():
            if fid not in self.frames or not isinstance(value,dict) or type(value.get('completeness_checked')) is not bool:
                raise ValueError('整图检查记录无效')
            if not isinstance(value.get('note',''),str) or len(value.get('note',''))>2000:
                raise ValueError('整图备注无效')

    @staticmethod
    def apply_event(state,event):
        for rid in event.get('remove_reviews',[]):
            state['reviews'].pop(rid,None)
        state['reviews'].update(event.get('reviews',{}))
        state['frames'].update(event.get('frames',{}))
        state['revision']=event['revision'];state['updated_utc']=event['timestamp_utc']

    def commit(self,body,action,reviews=None,frames=None,remove=None):
        if body.get('revision')!=self.current['revision']:
            raise Conflict('另一个页面已保存新修改。请先重新载入最新记录，再保存本页修改。')
        event=dict(event_id=uuid.uuid4().hex,dataset_id=self.dataset_id,revision=self.current['revision']+1,
                   timestamp_utc=now(),action=action,origin='explicit_user_correction_ui',
                   reviews=reviews or {},frames=frames or {},remove_reviews=remove or [])
        future=deepcopy(self.current);self.apply_event(future,event);self.validate_state(future)
        # The journal is authoritative. A crash before the snapshot is replaced is recovered on startup.
        with self.events_path.open('a',encoding='utf-8',newline='\n') as stream:
            stream.write(json.dumps(event,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())
        self.current=future
        atomic_json(self.state_path,self.current)
        return self.state()

    def state(self):
        with self.lock:
            return deepcopy(self.current)

    def mutate(self,action,body):
        if not isinstance(body,dict):
            raise ValueError('请求内容格式错误')
        with self.lock:
            if action=='frame':
                fid=body.get('frame_id');value=body.get('value')
                return self.commit(body,'review_frame',frames={fid:value})
            if action=='reset':
                rid=body.get('id');self.base_record(rid)
                return self.commit(body,'restore_original_prediction',remove=[rid])
            if action=='import':
                state=body.get('backup',{}).get('state',body.get('backup',{}))
                self.validate_state(state)
                reviews=deepcopy(state['reviews']);frames=deepcopy(state['frames'])
                # Import user decisions only. Never trust an imported whole-image approval or training flag.
                reviews={rid:self.normalized_review(rid,v,manual=v.get('manual',False),number=v.get('number')) for rid,v in reviews.items()}
                frames={fid:dict(completeness_checked=v['completeness_checked'],note=v.get('note',''),updated_utc=now()) for fid,v in frames.items()}
                return self.commit(body,'import_backup_merge',reviews=reviews,frames=frames)
            if action not in {'review','add'}:
                raise ValueError('不支持的修改操作')
            if action=='add':
                rid='manual_'+uuid.uuid4().hex
                fid=body.get('frame_id')
                if fid not in self.frames:
                    raise ValueError('未找到对应截图')
                number=max((self.base_record(r)['number'] for r in self.frame_records(fid)),default=0)+1
                value=self.normalized_review(rid,dict(body,frame_id=fid),manual=True,number=number)
            else:
                rid=body.get('id');base=self.base_record(rid)
                value=self.normalized_review(rid,dict(body,frame_id=base['frame_id']),manual=base['manual'],number=base['number'])
            response=self.commit(body,'add_missing_hero' if action=='add' else 'correct_record',reviews={rid:value})
            response['saved_id']=rid
            return response

    def normalized_review(self,rid,body,manual=False,number=None):
        status=body.get('status','pending');name=body.get('name','')
        if not isinstance(name,str):
            raise ValueError('英雄名称格式错误')
        name=name.strip()
        base=self.records.get(rid,dict(accepted=False,hero_name='unknown'))
        if status in {'hero','confirmed','corrected'}:
            status='confirmed' if base['accepted'] and name==base['hero_name'] else 'corrected'
        else:
            name=''
        return dict(frame_id=body.get('frame_id'),manual=manual,number=number,status=status,name=name,
                    xyxy=body.get('xyxy'),box_approved=False if status=='excluded' else body.get('box_approved',False),
                    note=body.get('note',''),exclusion_reason=body.get('exclusion_reason','') if status=='excluded' else '',
                    catalog_match=name in self.catalog,updated_utc=now(),review_origin='explicit_user_correction_ui',
                    identity_confirmed=status in {'confirmed','corrected'},training_eligible=False)

    def data_payload(self):
        return dict(dataset_id=self.dataset_id,captures=self.captures,frames=list(self.frames.values()),
                    records=list(self.records.values()),catalog=self.catalog,findings=self.findings,
                    state=self.state(),save_directory=str(self.directory),model_version='identity_optimized_20261117_v5')

    def export(self):
        with self.lock:
            state=self.state();rows=[]
            for f in self.frames.values():
                for rid in self.frame_records(f['id'],state):
                    original=self.base_record(rid,state);r=state['reviews'].get(rid)
                    rows.append(dict(id=rid,capture=f['capture'],frame=f['name'],source_sha256=f['source_sha256'],
                        number=original['number'],manual=original['manual'],original_name=original['hero_name'],
                        original_candidate=original['candidate_name'],original_score=original['score'],
                        original_xyxy=None if original['manual'] else original['xyxy'],
                        reviewed_name=r['name'] if r and r['identity_confirmed'] else None,
                        review_status=r['status'] if r else 'pending',
                        effective_xyxy=r['xyxy'] if r else original['xyxy'],
                        box_geometry_approved=bool(r and r['box_approved']),
                        exclusion_reason=r['exclusion_reason'] if r else '',note=r['note'] if r else '',
                        frame_completeness_checked=state['frames'].get(f['id'],{}).get('completeness_checked',False),
                        full_image_human_approved=False,training_eligible=False,split='test_observed'))
            return dict(schema_version=SCHEMA,dataset_id=self.dataset_id,exported_utc=now(),
                        purpose='human_corrections_on_observed_test_set',training_performed=False,
                        state=state,records=rows,provenance=self.provenance)


class Handler(BaseHTTPRequestHandler):
    server_version='CaptureCorrection/1.0'

    @property
    def store(self):
        return self.server.store

    def log_message(self,fmt,*args):
        if '/api/image/' not in self.path and '/api/crop/' not in self.path:
            super().log_message(fmt,*args)

    def send_bytes(self,body,content_type='application/json; charset=utf-8',status=200,filename=None):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if filename:
            self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.end_headers();self.wfile.write(body)

    def json(self,value,status=200):
        self.send_bytes(json.dumps(value,ensure_ascii=False).encode('utf-8'),status=status)

    def do_GET(self):
        route=unquote(urlsplit(self.path).path)
        try:
            if route=='/api/health':
                return self.json(dict(app='capture11_12_correction',dataset_id=self.store.dataset_id,revision=self.store.current['revision']))
            if route=='/api/data':
                return self.json(self.store.data_payload())
            if route=='/api/state':
                return self.json(self.store.state())
            if route.startswith('/api/image/'):
                path=self.store.images.get(route.removeprefix('/api/image/'))
                if not path: return self.json(dict(error='未找到截图'),404)
                return self.send_bytes(path.read_bytes(),'image/png')
            if route.startswith('/api/crop/'):
                rid=route.removeprefix('/api/crop/')
                if rid in self.store.crops:
                    return self.send_bytes(self.store.crops[rid].read_bytes(),'image/png')
                with self.store.lock:
                    record=self.store.base_record(rid);review=self.store.current['reviews'][rid]
                    with Image.open(self.store.images[record['frame_id']]) as im:
                        crop=im.crop(review['xyxy']).convert('RGB');crop.thumbnail((260,260))
                        out=io.BytesIO();crop.save(out,format='PNG')
                return self.send_bytes(out.getvalue(),'image/png')
            if route in {'/api/export/json','/api/export/csv'}:
                output=self.store.export()
                if route.endswith('/json'):
                    return self.send_bytes(json.dumps(output,ensure_ascii=False,indent=2).encode(),filename='captures11_12_corrections.json')
                stream=io.StringIO(newline='');rows=output['records'];writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                for row in rows:
                    safe={}
                    for key,value in row.items():
                        if isinstance(value,(list,dict)): value=json.dumps(value,ensure_ascii=False)
                        if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')): value="'"+value
                        safe[key]=value
                    writer.writerow(safe)
                return self.send_bytes(('\ufeff'+stream.getvalue()).encode('utf-8'),'text/csv; charset=utf-8',filename='captures11_12_corrections.csv')
            static={'/':'index.html','/index.html':'index.html','/app.js':'app.js','/styles.css':'styles.css'}
            if route in static:
                path=WEB/static[route]
                return self.send_bytes(path.read_bytes(),mimetypes.guess_type(path.name)[0]+'; charset=utf-8')
            self.json(dict(error='未找到页面'),404)
        except (ValueError,KeyError) as error:
            self.json(dict(error=str(error)),400)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except Exception as error:
            self.log_error('%s',error);self.json(dict(error='读取失败，请检查本地服务日志'),500)

    def do_POST(self):
        origin=self.headers.get('Origin')
        expected=f'http://127.0.0.1:{self.server.server_port}'
        if origin and origin!=expected:
            return self.json(dict(error='仅允许当前纠错页面保存'),403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':
            return self.json(dict(error='请发送 JSON 数据'),415)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=20*1024*1024:
                return self.json(dict(error='请求大小超限'),413)
            body=json.loads(self.rfile.read(length))
            route=urlsplit(self.path).path
            actions={'/api/review':'review','/api/add':'add','/api/frame':'frame','/api/reset':'reset','/api/import':'import'}
            if route not in actions:
                return self.json(dict(error='未找到操作'),404)
            self.json(self.store.mutate(actions[route],body))
        except Conflict as error:
            self.json(dict(error=str(error),revision=self.store.current['revision']),409)
        except (ValueError,KeyError,TypeError) as error:
            self.json(dict(error=str(error)),400)
        except Exception as error:
            self.log_error('%s',error);self.json(dict(error='保存遇到问题，请刷新核对记录后重试'),500)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8791)
    parser.add_argument('--review-directory',type=Path,default=REVIEWS)
    args=parser.parse_args()
    store=CorrectionStore(args.review_directory)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.store=store
    url=f'http://127.0.0.1:{server.server_port}'
    atomic_json(store.directory/'launch.json',dict(url=url,pid=os.getpid(),dataset_id=store.dataset_id,started_utc=now()))
    print(json.dumps(dict(url=url,images=len(store.frames),detections=len(store.records),save_directory=str(store.directory)),ensure_ascii=False),flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__=='__main__':
    main()
