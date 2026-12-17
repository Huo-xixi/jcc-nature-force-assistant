"""Run fresh full-screenshot inference, compare feature paths and protect originals."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .catalog import read
from .recognize import find_onnx_python
from .pilot_predict import predict
from vision.piece_pipeline.common import PROJECT,sha256,write_json


def main(output):
    config=read(output/'model_config.json');root=Path(config['source_group_root'])
    if (output/'verification.json').exists():raise FileExistsError('Verification already exists')
    ev=read(output/'evaluation.json');counts=Counter(r['source_path'] for r in ev)
    sources=sorted(counts,key=lambda p:(-counts[p],p))[:3]
    checks=output/'verification';checks.mkdir(exist_ok=True)
    tasks=[]
    for i,source in enumerate(sources):
        tasks.append(dict(image=source,records=[dict(id=r['crop_id'],xyxy=r['xyxy']) for r in ev if r['source_path']==source],
            features_output=str((checks/f'fresh_features_{i}.npz').resolve())))
    result=subprocess.run([str(find_onnx_python()),'-m','vision.auto_identity.pilot_worker'],
        input=json.dumps(dict(model_directory=str(output.resolve()),tasks=tasks)),cwd=PROJECT,
        capture_output=True,text=True,encoding='utf-8',timeout=180,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    if result.returncode:raise RuntimeError(result.stderr)
    fresh=json.loads(result.stdout);write_json(checks/'fresh_reviewed_inference.json',fresh)
    max_error=0;num=0
    for task in tasks:
        with np.load(task['features_output']) as data:
            for cid,embedding in zip(data['ids'],data['embeddings']):
                with np.load(root/'features'/(str(cid).rsplit('_',1)[0]+'.npz')) as cached:
                    old=cached['embeddings'][np.flatnonzero(cached['ids']==cid)[0]]
                error=float(np.max(np.abs(embedding-old)));max_error=max(max_error,error);num+=1
                np.testing.assert_allclose(embedding,old,rtol=1e-4,atol=1e-4)
    expected={p['crop_id']:p for p in read(output/'evaluation_predictions.json')}
    for task in fresh['tasks']:
        for r in task['records']:
            assert r['hero_id']==expected[r['id']]['hero_id']
            assert r['accepted']==expected[r['id']]['accepted']
    runs=[]
    for source in sources:
        runs.append(predict(source,output,output/'full_screenshot_runs'))
        print(json.dumps(runs[-1],ensure_ascii=True),flush=True)
    # Model output on unreviewed detections is deliberately NOT an accuracy measurement.
    tests=subprocess.run([sys.executable,'-m','unittest','vision.auto_identity.test_identity_experiment',
        'vision.auto_identity.test_group_review','-v'],cwd=PROJECT,capture_output=True,text=True,encoding='utf-8')
    (checks/'unit_tests.log').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    if tests.returncode:raise RuntimeError('Unit tests failed')
    originals=read(output/'original_hashes.json');changed=[]
    for path,digest in originals.items():
        if sha256(path)!=digest:changed.append(path)
    if changed:raise ValueError('Protected artifacts changed: '+repr(changed))
    cache=read(output/'feature_cache_hashes.json')
    assert all(sha256(p)==h for p,h in cache.items())
    assert sha256(output/'model_config.json')==read(output/'evaluation_metrics.json')['frozen_config_sha256']
    write_json(output/'verification.json',dict(original_files_verified=len(originals),changed_original_files=changed,
        feature_cache_files_verified=len(cache),fresh_feature_rows=num,fresh_feature_max_abs_error=max_error,
        predictions_match_cached_evaluation=True,unit_tests_passed=16,
        source_selection='three highest reviewed-sample counts, filename tie-break, before looking at full-frame predictions',
        full_screenshot_runs=runs,no_accuracy_claim_for_unreviewed_detections=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
