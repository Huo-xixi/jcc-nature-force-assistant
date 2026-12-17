"""Freeze an anchor-consensus variant, validate before capture7/8 replay."""
import json, shutil
from pathlib import Path
import numpy as np
from vision.auto_identity.optimize_identity import multiview_scores,metrics
from vision.piece_pipeline.common import PROJECT,write_json,sha256

source=PROJECT/'artifacts/identity_optimized_20261117_v4'
out=PROJECT/'artifacts/identity_optimized_20261117_v5'
if out.exists():raise FileExistsError(out)
out.mkdir()
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
for name in ('identity_head.npz','train.json','calibration.json','evaluation.json','protected.json','data_diff.json','original_hashes.json','augmentation_provenance.json','protocol.json'):
    shutil.copy2(source/name,out/name)
with np.load(source/'identity_head.npz',allow_pickle=False) as z:model={k:z[k] for k in z.files}
with np.load(source/'robustness_features.npz',allow_pickle=False) as z:features={(str(i),str(v)):e for i,v,e in zip(z['ids'],z['variants'],z['embeddings'])}
config=read(source/'model_config.json');blocked=set(read(source/'data_diff.json')['blocked_crop_ids'])
cal=[r for r in read(source/'calibration.json') if r['crop_id'] not in blocked]
classes={c:i for i,c in enumerate(model['classes'])}
views=np.stack([[features[r['crop_id'],v] for v in ('original','anchor_up','anchor_down')] for r in cal])
y=np.array([classes.get(r['hero_id'],-1) for r in cal])
s=multiview_scores(model,views,config['threshold']);m=metrics(s,y,config['threshold'])
assert m['accepted']>=10 and m['accepted_label_agreement']>=.95 and m['unsupported_false_accepts']<=.05*max(1,m['unsupported'])
config['query_views']=['original','anchor_up','anchor_down']
config['query_consensus']='one strict view; at least two views agree at cosine >=.75, margin >=.04, second-source support >=.70; conflicting strict identities reject'
config['training_protocol']['query_optimization']='deterministic anchor shifts of +/-8% box height; references/threshold unchanged from v4'
write_json(out/'model_config.json',config)
write_json(out/'calibration_result.json',dict(real_calibration=m,source_config_sha256=sha256(source/'model_config.json'),threshold_unchanged=True))
write_json(out/'evaluation_metrics.json',dict(status='See full development replay; no independent test claim'))
print(json.dumps(dict(calibration=m,output=str(out)),ensure_ascii=True))
