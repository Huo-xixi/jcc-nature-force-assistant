"""Re-run identities on exactly the baseline YOLO boxes; preserve denominator."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json, os, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .catalog import read
from .capture_test import preview
from .recognize import find_onnx_python
from vision.piece_pipeline.common import PROJECT, sha256, write_json

def render(out, result, config, names):
    template=(PROJECT/'vision/auto_identity/web/capture_test.html').read_text(encoding='utf-8')
    t=config['threshold'];s=result['summary'];baseline=s['baseline_accepted']
    template=template.replace('冻结模型测试','优化版开发回放').replace('19 英雄首轮模型',str(len(names))+' 英雄参考库')
    template=template.replace('固定使用前一轮模型和阈值；本次运行没有训练或调参。相似度 ≥0.90 且候选差值 ≥0.10 才输出名字。',
        f"新参考库使用第2、3、4、6次审核训练数据；阈值由第5次校准。最佳相似度 ≥{t['score']}，不同源图的第二参考相似度 ≥{t['support']}，候选差值 ≥{t['margin']}。")
    panel=f'<section style="padding:12px 28px"><b>同一批 {s["detections"]} 个检测框：旧版 {baseline} → 优化版 {s["accepted"]} 个名字。</b> <span>未删减检测框、未用本批截图训练。相似度是参考匹配分数，不是正确概率。此批此前已观察，属于开发回放。</span></section>'
    if config.get('query_views'):
        panel+='<section style="padding:0 28px 12px">原位置及上下偏移三个位置：至少两个位置支持同一英雄，至少一个位置通过严格阈值；严格候选相互冲突则返回 unknown。</section>'
    if (out/'新增名字与参考图对照.jpg').exists():
        panel+='<section style="padding:0 28px 12px"><a href="新增名字与参考图对照.jpg" target="_blank">查看新增输出与两张审核参考图对照</a>。按每个输出英雄中最低相似度选取例子；仍有外观不符疑点，不是正确性认证。</section>'
    payload=json.dumps(dict(summary=s,frames=result['frames'],supported=names),ensure_ascii=False).replace('<','\\u003c')
    page=template.replace('__CAPTURE_LABEL__',s['capture_label']).replace('__VISUAL_FINDINGS__',panel).replace('__TEST_DATA__',payload)
    (out/(s['capture_label']+'测试.html')).write_text(page,encoding='utf-8')

def run(model_dir,baseline,out,cache=None):
    if out.exists():raise FileExistsError('Use a fresh result directory')
    out.mkdir(parents=True);(out/'features').mkdir();start=time.perf_counter()
    old=read(baseline/'results.json');config=read(model_dir/'model_config.json')
    fixed={str(p):sha256(p) for p in [baseline/'results.json',model_dir/'model_config.json',model_dir/'identity_head.npz']}
    request=read(baseline/'identity_request.json');request['model_directory']=str(model_dir)
    previous_tasks=read(cache/'identity_request.json')['tasks'] if cache else []
    if cache:
        cache_config=read(Path(read(cache/'identity_request.json')['model_directory'])/'model_config.json')
        assert cache_config['feature_model_sha256']==config['feature_model_sha256']
        assert cache_config['meta_sha256']==config['meta_sha256']
        if config.get('query_views'):assert cache_config.get('query_views')==config['query_views']
    for i,task in enumerate(request['tasks']):
        task['features_output']=str(out/'features'/f'{i:04d}.npz')
        if cache and task['records']:
            previous=previous_tasks[i]
            assert previous['image']==task['image'] and previous['records']==task['records']
            task['features_input']=str(cache/'features'/f'{i:04d}.npz')
            fixed[task['features_input']]=sha256(task['features_input'])
    write_json(out/'identity_request.json',request)
    result=subprocess.run([str(find_onnx_python()),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),
        capture_output=True,text=True,encoding='utf-8',cwd=PROJECT,timeout=600,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    (out/'worker.stderr.log').write_text(result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError(result.stderr)
    identities=json.loads(result.stdout);write_json(out/'identity_worker_result.json',identities)
    frames=[];changes=[]
    assert len(old['frames'])==len(identities['tasks'])
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    for i,(frame,task) in enumerate(zip(old['frames'],identities['tasks'])):
        rows=[];assert len(frame['records'])==len(task['records'])
        for before,after in zip(frame['records'],task['records']):
            assert before['id']==after['id'] and before['xyxy']==after['xyxy']
            row=dict(before,**after);row['crop']=Path(os.path.relpath(baseline/before['crop'],out)).as_posix()
            row['baseline_name']=before['hero_name'];row['baseline_accepted']=before['accepted'];rows.append(row)
            if (before['hero_name'],before['accepted'])!=(after['hero_name'],after['accepted']):
                changes.append(dict(frame=frame['name'],number=before['number'],before=before['hero_name'],after=after['hero_name'],score=after['score'],crop=row['crop']))
        with Image.open(baseline/frame['original']) as im:im=im.convert('RGB')
        draw=ImageDraw.Draw(im)
        for row in rows:
            color='#51edb6' if row['accepted'] else '#ffbe55';x1,y1,x2,y2=row['xyxy']
            draw.rectangle(row['xyxy'],outline=color,width=3);pos=(x1,max(0,y1-30));label=f'#{row["number"]}'
            draw.rectangle(draw.textbbox(pos,label,font=font),fill='#102033');draw.text(pos,label,font=font,fill=color)
        folder=out/'previews';folder.mkdir(exist_ok=True);im.save(folder/f'{i:04d}.jpg',quality=93)
        frames.append(dict(frame,records=rows,accepted=sum(r['accepted'] for r in rows),preview=f'previews/{i:04d}.jpg',
            original=Path(os.path.relpath(baseline/frame['original'],out)).as_posix(),identity_seconds=task['total_seconds']))
    named=[r for f in frames for r in f['records'] if r['accepted']];total=sum(f['count'] for f in frames)
    s=dict(old['summary'],completed_utc=datetime.now(timezone.utc).isoformat(),accepted=len(named),unknown=total-len(named),
        accepted_fraction=len(named)/total,baseline_accepted=old['summary']['accepted'],baseline_fraction=old['summary']['accepted_fraction'],
        predicted_names=dict(Counter(r['hero_name'] for r in named).most_common()),frames_with_names=sum(f['accepted']>0 for f in frames),
        identity_worker_seconds=identities['total_seconds'],total_wall_seconds=time.perf_counter()-start,
        detection_wall_seconds=0,detections_reused=True,thresholds_changed=True,training_performed=False,
        model_directory=str(model_dir),accuracy=None,precision=None,recall=None,independent_game_proven=False,
        evaluation_kind='previously_observed_development_replay',denominator_unchanged=True,
        features_reused=bool(cache),timing_note='cached features: timing is identity scoring only' if cache else 'fresh feature extraction and identity scoring')
    s.setdefault('capture_group','capture8');s.setdefault('capture_label','第八次采集')
    data=dict(summary=s,frames=frames);write_json(out/'results.json',data);write_json(out/'prediction_changes.json',changes)
    assert all(sha256(p)==h for p,h in fixed.items())
    assert all(sha256(f['source'])==f['source_sha256'] for f in old['frames'])
    write_json(out/'verification.json',dict(originals_unchanged=True,frozen_hashes=fixed,raw_sources_verified=len(frames),
        same_detection_boxes=True,same_denominator=total,predictions_are_not_ground_truth=True))
    with np.load(model_dir/'identity_head.npz',allow_pickle=False) as z: names=z['names'].tolist()
    render(out,data,config,names)
    print(json.dumps(s,ensure_ascii=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-directory',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--feature-cache',type=Path)
    a=p.parse_args();run(a.model_directory.resolve(),a.baseline.resolve(),a.output.resolve(),a.feature_cache.resolve() if a.feature_cache else None)
