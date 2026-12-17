"""Expand reviewed identity references; chronological same-match development test."""
import json, subprocess, os, sys
from pathlib import Path
import numpy as np
from vision.piece_pipeline.common import PROJECT, sha256
from vision.auto_identity.recognize import find_onnx_python
from vision.auto_identity.video_demo import associate
from vision.auto_identity.identity_experiment import normalized

A=PROJECT/'artifacts'; BASE=A/'identity_optimized_20261117_v5'; FULL='--full' in sys.argv; OUT=A/('identity_capture11_20261130_full_v2' if FULL else 'identity_capture11_20261130_v1')
OUT.mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
state=read(A/'captures11_12_corrections_20261126_v1/corrections.json')
folder=A/'captures11_12_test_20261126_v1/frozen/capture11'
payload=read(folder/'results.json'); tasks=[];truth={};train_ids=set();test_ids=set()
for frame in payload['frames']:
    records=[]
    number=int(Path(frame['name']).stem.split('_')[-1])
    # 1..16 training, 17..23 temporal gap, >=24 held development.
    partition='train' if FULL or number<=16 else 'test' if number>=24 else 'gap'
    if partition=='gap': continue
    for row in frame['records']:
        review=state['reviews'].get(row['id'])
        if not review or review['status'] not in ('confirmed','corrected','excluded'): continue
        name=review['name'] if review['status']!='excluded' else '非棋子'
        if partition=='train' and name=='非棋子': continue
        truth[row['id']]=dict(name=name,partition=partition,source_sha256=frame['source_sha256'],xyxy=review['xyxy'])
        (train_ids if partition=='train' else test_ids).add(row['id'])
        records.append(dict(id=row['id'],xyxy=review['xyxy']))
    if records:
        tasks.append(dict(image=str((folder/frame['original']).resolve()),records=records,
                          features_output=str(OUT/(Path(frame['name']).stem+'.npz'))))
write(OUT/'truth_split.json',truth)
def worker(model,tasks,name):
    request=OUT/(name+'_request.json'); result=OUT/(name+'_predictions.json')
    write(request,dict(model_directory=str(model),tasks=tasks))
    with request.open(encoding='utf-8') as i,result.open('w',encoding='utf-8') as o,(OUT/(name+'.stderr')).open('w',encoding='utf-8') as e:
        p=subprocess.run([str(find_onnx_python()),'-m','vision.auto_identity.pilot_worker'],stdin=i,stdout=o,stderr=e,cwd=PROJECT,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    if p.returncode:raise RuntimeError((OUT/(name+'.stderr')).read_text(encoding='utf-8'))
    return read(result)
print('Extracting reviewed samples',len(train_ids),len(test_ids),flush=True)
baseline=worker(BASE,tasks,'baseline')
with np.load(BASE/'identity_head.npz',allow_pickle=False) as z:model={k:z[k] for k in z.files}
names=list(model['names']);classes=list(model['classes']);catalog=read(PROJECT/'vision/shop_manifest.json')['champions']
byname={c['name']:str(c.get('id',c.get('hero_id',''))) for c in catalog}
features=[];labels=[];sources=[];ids=[];variants=[]
for task in tasks:
    with np.load(task['features_output'],allow_pickle=False) as z:
        views=z['view_embeddings']
        for index,rid in enumerate(z['ids'].tolist()):
            if rid not in train_ids:continue
            row=truth[rid];name=row['name']
            if name not in names:
                names.append(name);classes.append(byname.get(name) or 'capture11_'+name)
            for v,label in enumerate(('original','anchor_up','anchor_down')):
                features.append(views[index,v]);labels.append(names.index(name));sources.append(row['source_sha256']);ids.append(rid);variants.append(label)
model['classes']=np.array(classes);model['names']=np.array(names)
for key,extra in dict(train_features=normalized(np.asarray(features,np.float32)),train_labels=np.array(labels),train_source_ids=np.array(sources),train_crop_ids=np.array(ids),train_variants=np.array(variants)).items():
    model[key]=np.concatenate([model[key],extra])
np.savez_compressed(OUT/'identity_head.npz',**model)
config=read(BASE/'model_config.json');config['head_sha256']=sha256(OUT/'identity_head.npz')
config['training_protocol'].update(capture11_reviewed_training_crops=len(train_ids),capture11_train_frames='1..16',capture11_gap_frames='17..23',capture11_development_frames='>=24',threshold_changed=False)
config['limitations'].append('capture11 now partly training data; same-match later frames are observed development, not independent test')
write(OUT/'model_config.json',config)
for task in tasks:
    task['features_input']=task.pop('features_output')
new=worker(OUT,tasks,'expanded')
def metric(result):
    rows=[r for t in result['tasks'] for r in t['records'] if r['id'] in test_ids]
    named=[r for r in rows if r['accepted']];correct=[r for r in named if r['hero_name']==truth[r['id']]['name']]
    return dict(total=len(rows),named=len(named),correct=len(correct),errors=len(named)-len(correct),output_rate=len(named)/len(rows) if rows else None,named_precision=len(correct)/len(named) if named else None,wrong=[dict(id=r['id'],truth=truth[r['id']]['name'],prediction=r['hero_name']) for r in named if r['hero_name']!=truth[r['id']]['name']])
report=dict(training_crops=len(train_ids),development_crops=len(test_ids),baseline=metric(baseline),expanded=metric(new),threshold=config['threshold'],independent_test=False,review_snapshot_sha256=sha256(A/'captures11_12_corrections_20261126_v1/corrections.json'))
write(OUT/'comparison.json',report);print(json.dumps(report,ensure_ascii=True),flush=True)
# Re-run the same 211 video detections with the expanded reference model.
video=read(A/'video11_20261130/results.json')
vtasks=[dict(image=str(A/'video11_20261130/frames'/f"{f['frame_index']:08}.jpg"),records=[dict(id=r['id'],xyxy=r['xyxy']) for r in f['records']]) for f in video['frames']]
prediction=worker(OUT,vtasks,'video')
for frame,task in zip(video['frames'],prediction['tasks']):
    for row,pred in zip(frame['records'],task['records']):row.update(pred)
associate(video['frames'],video['source']['interval'])
rows=[r for f in video['frames'] for r in f['records']]
video['source']['model']=str(OUT)
video['summary'].update(single_frame_named=sum(r['accepted'] for r in rows),stable_named=sum(r['stable'] for r in rows),measured_accuracy=None)
write(OUT/'video_results.json',video)
print('VIDEO',json.dumps(video['summary']),flush=True)
