"""Fresh inference on user-reviewed capture11 boxes, with posthoc score gates."""
from pathlib import Path
import json, subprocess, time, hashlib, csv
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts'
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT=ART/('capture11_fresh_reviewed_test_'+stamp)
OUT.mkdir()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=ART/'capture11_direct_20261124_v4/results.json'
state_path=ART/'captures11_12_corrections_20261126_v1/corrections.json'
state=read(state_path); old=read(source)
model=ART/'identity_optimized_20261117_v5'
config=read(model/'model_config.json')
protected=[model/'model_config.json',model/'identity_head.npz',Path(config['feature_model']),Path(config['meta']),state_path]
before={str(p):sha(p) for p in protected}
tasks=[];truth={};historical={}
for f in old['frames']:
    records=[]
    for b in f['records']:
        h=state['reviews'].get(b['id'])
        if not h or h['status'] not in ('confirmed','corrected','excluded'):continue
        if h['xyxy']!=b['xyxy']:raise ValueError('Changed geometry needs separate evaluation')
        records.append(dict(id=b['id'],xyxy=b['xyxy']))
        truth[b['id']]=dict(frame=f['name'],number=b['number'],truth=h['name'] if h['status']!='excluded' else '非棋子',review_status=h['status'])
        historical[b['id']]=b
    if records:
        image=Path(f['source'])
        if sha(image)!=f['source_sha256']:raise ValueError('Source image changed')
        tasks.append(dict(image=str(image),records=records))
request=dict(model_directory=str(model),tasks=tasks)
(OUT/'request.json').write_text(json.dumps(request,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'truth_snapshot.json').write_text(json.dumps(truth,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(output=str(OUT),frames=len(tasks),boxes=len(truth),mode='fresh ONNX inference; no feature cache'),ensure_ascii=False),flush=True)
t=time.perf_counter()
proc=subprocess.run([str(ROOT.parent/'TFT-Copilot-Test/.venv/Scripts/python.exe'),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),text=True,encoding='utf-8',capture_output=True,cwd=ROOT,timeout=900)
elapsed=time.perf_counter()-t
(OUT/'worker.stderr.log').write_text(proc.stderr,encoding='utf-8')
if proc.returncode:raise RuntimeError(proc.stderr)
result=json.loads(proc.stdout)
(OUT/'fresh_predictions.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
preds=[b for f in result['tasks'] for b in f['records']]
assert len(preds)==len(truth) and {b['id'] for b in preds}==set(truth)
metrics=[];output_rows=[]
for threshold in (.85,.88,.90):
    named=[b for b in preds if b['accepted'] and b['score']>=threshold]
    good=[b for b in named if b['hero_name']==truth[b['id']]['truth']]
    errors=[dict(**truth[b['id']],prediction=b['hero_name'],score=b['score'],id=b['id']) for b in named if b['hero_name']!=truth[b['id']]['truth']]
    metrics.append(dict(score_gate=threshold,boxes=len(preds),named=len(named),correct=len(good),incorrect=len(errors),unknown=len(preds)-len(named),named_precision=len(good)/len(named) if named else None,output_fraction=len(named)/len(preds),errors=errors))
for b in preds:output_rows.append(dict(**truth[b['id']],id=b['id'],predicted=b['hero_name'],accepted=b['accepted'],score=b['score'],candidate=b['candidate_name']))
with (OUT/'逐框结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(output_rows[0]));w.writeheader();w.writerows(output_rows)
after={str(p):sha(p) for p in protected}
report=dict(model=str(model),new_weights_trained=False,fresh_inference=True,feature_cache_used=False,frames=len(tasks),boxes=len(preds),review_revision=state['revision'],process_wall_seconds=elapsed,worker_seconds=result.get('total_seconds'),provider=result.get('provider'),model_load_seconds=result.get('model_load_seconds'),metrics=metrics,unchanged=before==after,sha256_before=before,sha256_after=after,changed_predictions_vs_historical=sum(b['hero_name']!=historical[b['id']]['hero_name'] or b['accepted']!=historical[b['id']]['accepted'] for b in preds),limitation='已观察、交互选择的开发核验样本；门槛对比为事后分析，不是独立新对局测试。三档是相同权重的额外分数过滤，不是三个新模型。')
(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
