"""Local group review with append-only decisions and explicit identity confirmation."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import threading
from urllib.parse import unquote,urlsplit
import uuid

from .catalog import read
from vision.piece_pipeline.common import PROJECT,sha256,write_json

LOCK=threading.RLock()


class ReviewStore:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.base=read(self.root/'review_data.json')
        self.manifest_hash=sha256(self.root/'review_data.json')
        self.records=self.base['records']
        priority=self.root/'priority_groups.json'
        self.priority=set(read(priority)['group_ids']) if priority.exists() else set()
        notes=self.root/'assistant_observations.json'
        self.notes=read(notes)['observations'] if notes.exists() else {}
        self.events_path=self.root/'reviews/events.jsonl'
        self.groups={g['id']:dict(g) for g in self.base['groups']}
        self.original_members={g['id']:list(g['members']) for g in self.base['groups']}
        self.revision=0
        if self.events_path.exists():
            for line in self.events_path.read_text(encoding='utf-8').splitlines():
                event=json.loads(line)
                if event['manifest_sha256']!=self.manifest_hash: raise ValueError('Stale review manifest')
                for gid in event['remove']: self.groups.pop(gid,None)
                self.groups.update(event['replace'])
                self.revision=event['revision']

    def group_summary(self,g):
        r=dict(g)
        r['count']=len(g['members'])
        r['occurrences']=sum(len(self.records[c]['occurrence_ids']) for c in g['members'])
        r['previews']=[self.records[c]['crop'] for c in g['members'][:5]]
        r['captures']=sorted({cap for c in g['members'] for cap in self.records[c]['capture_groups']})
        r['priority']=g['id'] in self.priority
        r['assistant_observation']=self.notes.get(g['id']) if g['members']==self.original_members.get(g['id']) else None
        return r

    def state(self):
        with LOCK:
            groups=[self.group_summary(g) for g in self.groups.values()]
            groups.sort(key=lambda g:(g.get('quality_warning',False),not bool(g.get('suggested_name')),
                                      -len(g['captures']),-g['count'],g['id']))
            return dict(revision=self.revision,manifest_sha256=self.manifest_hash,groups=groups,
                api_version='identity_group_review_v1',
                summary=read(self.root/'summary.json'),catalog=self.base['catalog'],
                priority_count=len(self.priority),
                review_counts=dict(Counter(g['status'] for g in groups)))

    def detail(self,gid):
        with LOCK:
            if gid not in self.groups: raise ValueError('Group not found')
            g=self.group_summary(self.groups[gid])
            return dict(group=g,records=[self.records[c] for c in g['members']],revision=self.revision)

    def reset(self,g,members):
        value=dict(g,members=members,status='pending',hero_name=None,hero_id=None)
        if members!=g['members']:
            value.update(seed=members[0],related=[],min_seed_similarity=None,
                         suggested_name=None,candidate_votes={},suggestion_basis='user_regrouped_pending_review')
        value.pop('reviewer',None)
        value.pop('reviewed_utc',None)
        return value

    def mutate(self,payload):
        with LOCK:
            if payload.get('revision')!=self.revision: raise ValueError('页面已过期，请刷新后重试')
            gid=payload.get('group_id')
            if gid not in self.groups: raise ValueError('Unknown group')
            g=self.groups[gid];action=payload.get('action')
            replace={};remove=[]
            if action=='exclude':
                selected=payload.get('selected',[])
                if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(g['members']):
                    raise ValueError('Select valid, unique crops')
                reviewer=str(payload.get('reviewer','')).strip()
                reason=str(payload.get('reason','')).strip()
                if payload.get('confirmed') is not True or not reviewer or len(reviewer)>80 or not reason or len(reason)>1000:
                    raise ValueError('排除图片需要明确确认、审核人和原因')
                rest=[c for c in g['members'] if c not in selected]
                dest='X'+uuid.uuid4().hex[:10] if rest else gid
                rejected=self.reset(g,selected)
                rejected.update(id=dest,seed=selected[0],related=[],suggested_name=None,candidate_votes={},
                    min_seed_similarity=None,suggestion_basis='explicit_user_exclusion',status='rejected',
                    reviewer=reviewer,reviewed_utc=datetime.now(timezone.utc).isoformat(),
                    exclusion_reason=reason,excluded_from=gid)
                replace[dest]=rejected
                if rest:
                    # Removing reviewed examples narrows the approved set; it adds no new identity claims.
                    value=dict(g,members=rest,seed=rest[0],related=[],candidate_votes={},
                        min_seed_similarity=None,suggested_name=None,suggestion_basis='reviewed_subset_after_exclusion')
                    replace[gid]=value
            elif action in {'split','move'}:
                selected=payload.get('selected',[])
                if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(g['members']):
                    raise ValueError('Select valid, unique crops')
                rest=[c for c in g['members'] if c not in selected]
                if action=='split':
                    if not rest: raise ValueError('拆分请至少留一张在原组；整组可直接移动')
                    dest='S'+uuid.uuid4().hex[:10]
                    replace[dest]=dict(self.reset(g,selected),id=dest,seed=selected[0],related=[],suggested_name=None)
                else:
                    dest=payload.get('target_group')
                    if dest not in self.groups or dest==gid: raise ValueError('Invalid target group')
                    replace[dest]=self.reset(self.groups[dest],self.groups[dest]['members']+selected)
                if rest: replace[gid]=self.reset(g,rest)
                else: remove=[gid]
            elif action in {'confirm_same','approve_identity','reject','reset'}:
                value=self.reset(g,list(g['members']))
                if action!='reset':
                    if payload.get('confirmed') is not True: raise ValueError('请先勾选已检查整组图片')
                    reviewer=str(payload.get('reviewer','')).strip()
                    if not reviewer or len(reviewer)>80: raise ValueError('请填写审核人')
                    value.update(reviewer=reviewer,reviewed_utc=datetime.now(timezone.utc).isoformat())
                if action=='approve_identity':
                    hero_id=str(payload.get('hero_id',''))
                    matches=[h for h in self.base['catalog'] if h['hero_id']==hero_id]
                    if len(matches)!=1: raise ValueError('请选择明确的英雄资源 ID')
                    # Re-check the exact crop bytes that the reviewer is approving.
                    for cid in g['members']:
                        row=self.records[cid]
                        if sha256(self.root/row['crop'])!=row['crop_sha256']: raise ValueError('裁剪文件变化，请重新构建审核包')
                    value.update(status='approved_identity',hero_id=hero_id,hero_name=matches[0]['name'])
                elif action=='confirm_same': value['status']='confirmed_same'
                elif action=='reject': value['status']='rejected'
                replace[gid]=value
            else: raise ValueError('Unknown action')
            event=dict(event_id=uuid.uuid4().hex,revision=self.revision+1,manifest_sha256=self.manifest_hash,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),action=action,group_id=gid,
                origin='explicit_group_review_ui',replace=replace,remove=remove)
            if action=='exclude':
                event.update(origin='explicit_user_exclusion',selected=list(selected),reason=reason,reviewer=reviewer)
            self.events_path.parent.mkdir(exist_ok=True)
            with self.events_path.open('a',encoding='utf-8',newline='\n') as file:
                file.write(json.dumps(event,ensure_ascii=False)+'\n');file.flush();os.fsync(file.fileno())
            self.groups.update(replace)
            for key in remove: self.groups.pop(key,None)
            self.revision+=1
            return dict(ok=True,revision=self.revision,group_id=dest if action in {'split','move'} else gid)

    def export(self):
        with LOCK:
            # Export review decisions and occurrence IDs only; this never starts training.
            result=[]
            for g in self.groups.values():
                if g['status']!='approved_identity': continue
                for cid in g['members']:
                    row=self.records[cid]
                    if sha256(self.root/row['crop'])!=row['crop_sha256']:
                        raise ValueError('已审核裁剪文件发生变化，无法导出，请重新核查')
                    result.append(dict(crop_id=cid,crop=row['crop'],crop_sha256=row['crop_sha256'],
                        occurrence_ids=row['occurrence_ids'],capture_groups=row['capture_groups'],
                        protected_development=row['protected_development'],hero_id=g['hero_id'],hero_name=g['hero_name'],
                        reviewer=g['reviewer'],reviewed_utc=g['reviewed_utc'],identity_origin='human_group_review',
                        training_split='unassigned',localization_origin='yolo_prediction'))
            return dict(schema_version=1,manifest_sha256=self.manifest_hash,revision=self.revision,
                approved_crops=result,training_started=False,training_dataset_created=False,
                protected_capture1_policy='Never place capture1 or historical development images into training',
                source_provenance_file='crops.json',independent_test_set=False)


def handler_for(root):
    store=ReviewStore(root);root=store.root
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def response(self,data,status=200):
            raw=json.dumps(data,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            try:
                path=unquote(urlsplit(self.path).path)
                if path=='/api/state': return self.response(store.state())
                if path.startswith('/api/group/'): return self.response(store.detail(path.rsplit('/',1)[-1]))
                if path=='/api/export': return self.response(store.export())
                if path=='/': file=Path(__file__).with_name('web')/'groups.html'
                elif path.startswith('/files/'):
                    file=(root/path[7:]).resolve()
                    if not file.is_relative_to(root): return self.response(dict(error='Forbidden'),403)
                    # Serve only review artifacts, not ONNX binaries or executable code.
                    if file.suffix.lower() not in {'.png','.jpg','.json','.md'}: return self.response(dict(error='Forbidden'),403)
                else: return self.response(dict(error='Not found'),404)
                if not file.is_file(): return self.response(dict(error='Not found'),404)
                raw=file.read_bytes();self.send_response(200)
                self.send_header('Content-Type',mimetypes.guess_type(file)[0] or 'application/octet-stream')
                self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store')
                self.end_headers();self.wfile.write(raw)
            except (ValueError,KeyError,OSError) as e:self.response(dict(error=str(e)),400)
        def do_POST(self):
            try:
                host=self.headers.get('Host','');origin=self.headers.get('Origin')
                if host.split(':')[0] not in {'127.0.0.1','localhost'} or (origin and origin!='http://'+host):
                    return self.response(dict(error='Local same-origin requests only'),403)
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<262144:return self.response(dict(error='Invalid request size'),413)
                if self.path!='/api/review':return self.response(dict(error='Not found'),404)
                return self.response(store.mutate(json.loads(self.rfile.read(size))))
            except (ValueError,KeyError,TypeError,OSError) as e:self.response(dict(error=str(e)),400)
    return Handler


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=PROJECT/'artifacts/identity_groups_20261117')
    p.add_argument('--port',type=int,default=8768)
    a=p.parse_args();server=ThreadingHTTPServer(('127.0.0.1',a.port),handler_for(a.root))
    server.daemon_threads=True
    print(f'Group review ready: http://127.0.0.1:{a.port}/',flush=True)
    server.serve_forever()
