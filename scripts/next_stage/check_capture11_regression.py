import json
from pathlib import Path
import numpy as np
from vision.piece_pipeline.common import PROJECT
from vision.auto_identity.identity_experiment import load_features
from vision.auto_identity.optimize_identity import reference_scores,accepted
A=PROJECT/'artifacts';base=A/'identity_optimized_20261117_v5';out=A/'identity_capture11_20261130_full_v2'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def load(p):
 with np.load(p/'identity_head.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}
old,new=load(base),load(out);t=read(base/'model_config.json')['threshold'];results={}
blocked=set(read(base/'data_diff.json')['blocked_crop_ids'])
for split in ('calibration','evaluation'):
 rows=[r for r in read(base/(split+'.json')) if r['crop_id'] not in blocked]
 feat=load_features(A/'identity_groups_20261117',rows,out);x=np.stack([feat[r['crop_id']] for r in rows]);results[split]={}
 for name,m in [('baseline',old),('expanded',new)]:
  s=reference_scores(m,x);mask=accepted(s,t);pred=m['names'][s['top']];truth=np.array([r['hero_name'] for r in rows]);correct=mask&(pred==truth)
  results[split][name]=dict(total=len(rows),named=int(mask.sum()),correct=int(correct.sum()),errors=int((mask&~correct).sum()),output_rate=float(mask.mean()),named_precision=float(correct.sum()/mask.sum()) if mask.any() else None)
(out/'old_data_regression.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps(results))
