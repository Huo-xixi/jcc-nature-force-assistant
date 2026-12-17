"""Frozen-model inference on a new raw capture, without creating identity truth."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import html
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from .catalog import read
from .identity_experiment import image_signature
from .recognize import find_onnx_python
from vision.piece_pipeline.common import PROJECT,sha256,write_json,capture_group
from vision.piece_pipeline.detect import load_detector,run_detection


def overlap_audit(files,group_root):
    previous=read(group_root/'inventory.json')['images'];old_hash={r['sha256']:r for r in previous}
    new=[dict(path=str(p),sha256=sha256(p)) for p in files]
    exact=[dict(path=r['path'],previous_id=old_hash[r['sha256']]['id'],previous_captures=old_hash[r['sha256']]['capture_groups']) for r in new if r['sha256'] in old_hash]
    # Old source previews remain usable even when a user moves original folders.
    signatures=[image_signature(p,(128,72)) for p in files]
    bits=np.stack([s['bits'] for s in signatures]);near=[];checked=0
    for old in previous:
        p=group_root/'sources'/(old['id']+'.jpg')
        if not p.is_file():continue
        s=image_signature(p,(128,72));checked+=1
        for i in np.flatnonzero(np.count_nonzero(bits!=s['bits'],axis=1)<=4):
            t=signatures[i]
            if abs(np.log(s['aspect']/t['aspect']))>.02:continue
            mae=float(np.mean(np.abs(s['thumb']-t['thumb'])))
            if mae<=.025:near.append(dict(path=str(files[i]),previous_id=old['id'],previous_captures=old['capture_groups'],mae=mae))
    return dict(images=new,exact_overlap=exact,near_overlap=near,previous_previews_checked=checked,
        near_method='pHash <=4 and resized RGB MAE <=.025; old previews are JPEG, heuristic only',
        independent_game_proven=False,ground_truth_available=False)


def preview(run,predictions):
    with Image.open(run/'source.png') as im:im=im.convert('RGB')
    draw=ImageDraw.Draw(im);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    for i,r in enumerate(predictions):
        color='#51edb6' if r['accepted'] else '#ffbe55'
        x1,y1,x2,y2=r['xyxy'];draw.rectangle(r['xyxy'],outline=color,width=3)
        # Numbered boxes avoid overlapping long hero labels in crowded scenes.
        label=f'#{i+1}';pos=(x1,max(0,y1-30));rect=draw.textbbox(pos,label,font=font)
        draw.rectangle(rect,fill='#102033');draw.text(pos,label,font=font,fill=color)
    im.save(run/'identity_preview.jpg',quality=93)


def build_report(out,summary,frames,model):
    label=summary.get('capture_label','第八次采集')
    template=(Path(__file__).parent/'web/capture_test.html').read_text(encoding='utf-8')
    payload=json.dumps(dict(summary=summary,frames=frames,supported=model['supported_names']),ensure_ascii=False).replace('<','\\u003c')
    findings=read(out/'visual_findings.json') if (out/'visual_findings.json').exists() else []
    panel='<section style="padding:10px 28px">'
    if findings:
        panel+='<b>目视检查发现（疑点，未改标签）</b><ul>'+''.join('<li>'+html.escape(r['observation'])+'</li>' for r in findings)+'</ul>'
    if (out/'全部名字输出_未核实.jpg').exists():
        panel+='<a href="全部名字输出_未核实.jpg" target="_blank">查看全部名字输出裁剪图</a>　'
    if (out/'diagnostics/疑似身份混淆对照.jpg').exists():
        panel+='<a href="diagnostics/疑似身份混淆对照.jpg" target="_blank">查看疑似身份混淆对照</a>'
    panel+='</section>'
    t=model['threshold']
    rule=f"最佳参考相似度 ≥{t['score']}，参考支持度 ≥{t['support']}，与其他英雄的候选差值 ≥{t['margin']}。"
    if model['selected_model']=='reviewed_reference_v2':
        rule=rule.replace('参考支持度','来自不同原始截图的第二参考支持度')
    if model.get('query_views'):
        rule+=' 原位置及上下偏移8%：至少一个位置严格通过、至少两个位置支持同一身份，严格候选冲突返回 unknown。'
    template=template.replace('19 英雄首轮模型',f"{len(model['supported_names'])} 英雄冻结参考库")
    template=template.replace('固定使用前一轮模型和阈值；本次运行没有训练或调参。相似度 ≥0.90 且候选差值 ≥0.10 才输出名字。',
        '本次固定模型与阈值，没有训练或调参。'+rule)
    (out/(label+'测试.html')).write_text(template.replace('__TEST_DATA__',payload).replace('__VISUAL_FINDINGS__',panel).replace('__CAPTURE_LABEL__',html.escape(label)),encoding='utf-8')
    name_lines='\n'.join(f'| {name} | {n} |' for name,n in summary['predicted_names'].items())
    report=f'''# {label}冻结模型测试

测试时间：{summary['completed_utc']}。输入：{summary['source_directory']}。

实际完成 {summary['images']} 张截图，检测框合计 {summary['detections']} 个；输出名字 {summary['accepted']} 个，unknown {summary['unknown']} 个，名字输出比例 {summary['accepted_fraction']:.2%}。这些数字按帧计数，同一棋子在连续帧中可重复出现，不是独立英雄数量。

**没有完整的全图人工身份真值，整批准确率、精确率、召回率均未计算。名字输出比例也不是准确率。** 模型预测仅用于查看效果，没有回写为真实标签。

本轮完整使用 {summary.get('model_version','identity_pilot_20261117_v1')} 的冻结模型及阈值：{rule} 支持 {len(model['supported_names'])} 个英雄，名单见页面。本次运行未执行训练、阈值调节或选模型。

与已有分区源截图的哈希重合张数：{json.dumps(summary.get('split_overlap_images',{}),ensure_ascii=False)}。历史开发数据和分区交集必须按来源保留记录，未发现哈希交集也不能证明对局独立。

与前七次原始截图比较：完全相同文件 {summary['exact_overlap_images']} 张，疑似近重复 {summary['near_overlap_images']} 张。近重复检查使用旧预览 JPEG 做 pHash 与像素平均差比对，是启发式检查。没有检测到重复不等于证明来自独立对局。

## 输出名称分布（均为模型预测）

| 名称 | 检测框次数 |
|---|---:|
{name_lines}

## 速度与文件

检测阶段（含源图保存、裁剪和磁盘写入）{summary['detection_wall_seconds']:.2f} 秒；身份 worker（一次加载、逐帧提取特征）{summary['identity_worker_seconds']:.2f} 秒。身份阶段平均 {summary['identity_worker_seconds']/summary['images']:.3f} 秒/张。总处理 {summary['total_wall_seconds']:.2f} 秒，包含重复检查、模型加载与生成报告前处理，不能视为纯模型 FPS。

双击“{label}测试.html”即可离线查看。左侧按帧切换，右侧显示原画面检测编号和逐个裁剪结果；可以只显示已输出名称或 unknown 的棋子。需要分享时请保留整个目录，HTML 引用了 runs 中的图片。

results.json：所有截图、框坐标、检测分数、身份分数和候选差值。input_audit.json：原文件哈希与重复检查。frozen_model.json：模型与阈值快照。verification.json：来源与模型未修改检查。runs：逐图源图副本、裁剪、检测元数据与真实预测预览。

本次没有完整棋子位置真值，因此也不能计算检测召回率。没有自动验证截图实际赛季；适用范围沿用用户确认的自然之力。
'''
    if findings:report+='\n## 目视检查发现（未作为真实身份标签）\n\n'+'\n\n'.join(r['observation'] for r in findings)+'\n'
    (out/(label+'测试报告.md')).write_text(report,encoding='utf-8')


def run(source,model_dir,out):
    start=time.perf_counter();source=source.resolve();model_dir=model_dir.resolve();out=out.resolve()
    if out.exists():raise FileExistsError('Choose a new output directory; existing tests are immutable')
    files=sorted(p for p in source.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'})
    if not files:raise ValueError('No raw screenshots in the supplied directory')
    group=capture_group(source)
    if group=='unknown':raise ValueError('Cannot determine capture group from raw source path')
    number=int(group.removeprefix('capture'))
    numeral={1:'一',2:'二',3:'三',4:'四',5:'五',6:'六',7:'七',8:'八',9:'九',10:'十'}.get(number,str(number))
    label='第'+numeral+'次采集'
    config=read(model_dir/'model_config.json');group_root=Path(config['source_group_root'])
    if config['selected_model'] not in {'nearest_reference','reviewed_reference_v2'}:
        raise ValueError('Unsupported reference model: '+config['selected_model'])
    detector_info=read(group_root/'detection_summary.json')
    fixed=[model_dir/'model_config.json',model_dir/'identity_head.npz',Path(config['feature_model']),Path(config['meta']),Path(detector_info['model']),model_dir/'train.json',model_dir/'calibration.json',model_dir/'evaluation.json']
    baseline={str(p):sha256(p) for p in fixed}
    assert baseline[str(Path(config['feature_model']))]==config['feature_model_sha256']
    assert baseline[str(model_dir/'identity_head.npz')]==config['head_sha256']
    assert baseline[str(Path(detector_info['model']))]==detector_info['model_sha256']
    out.mkdir(parents=True)
    with np.load(model_dir/'identity_head.npz',allow_pickle=False) as data:supported=data['names'].tolist()
    model=dict(config,supported_names=supported)
    write_json(out/'frozen_model.json',dict(configuration=model,hashes=baseline,training_performed=False,thresholds_changed=False))
    print(f'Auditing {len(files)} new screenshots against previous captures',flush=True)
    audit=overlap_audit(files,group_root);write_json(out/'input_audit.json',audit)
    incoming_hashes={r['sha256'] for r in audit['images']}
    split_overlap={part:len(incoming_hashes & {r['source_sha256'] for r in read(model_dir/(part+'.json'))})
                   for part in ('train','calibration','evaluation','protected')}
    detector=load_detector(detector_info['model']);detection_started=time.perf_counter();detections=[]
    for i,file in enumerate(files):
        detections.append(run_detection(file,out/'runs',detector=detector,device='cpu',source_group=group))
        if (i+1)%10==0 or i==len(files)-1:print(f'Detection {i+1}/{len(files)}',flush=True)
    detection_seconds=time.perf_counter()-detection_started
    (out/'features').mkdir()
    tasks=[dict(image=d['source_image'],records=d['records'],features_output=str(out/'features'/f'{i:04d}.npz'))
           for i,d in enumerate(detections)]
    python=find_onnx_python()
    if not python:raise RuntimeError('Existing ONNX environment not found')
    request=dict(model_directory=str(model_dir),tasks=tasks)
    write_json(out/'identity_request.json',request)
    print('Running fixed identity worker on all detected pieces',flush=True)
    result=subprocess.run([str(python),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),
        capture_output=True,text=True,encoding='utf-8',cwd=PROJECT,timeout=600,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    (out/'identity_worker.stderr.log').write_text(result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError(result.stderr)
    identities=json.loads(result.stdout);write_json(out/'identity_worker_result.json',identities)
    assert len(identities['tasks'])==len(detections)
    frames=[]
    for detection,identity in zip(detections,identities['tasks']):
        run_dir=Path(detection['directory']);rows=[]
        assert identity['image']==detection['source_image']
        assert len(identity['records'])==len(detection['records'])
        for raw,pred in zip(detection['records'],identity['records']):
            assert raw['id']==pred['id']
            rows.append(dict(pred,number=raw['number'],detection_confidence=raw['confidence'],
                crop=(run_dir/raw['crop']).relative_to(out).as_posix()))
        preview(run_dir,rows);write_json(run_dir/'identities.json',rows)
        frames.append(dict(name=Path(detection['source_image']).name,source=detection['source_image'],
            source_sha256=detection['source_sha256'],count=len(rows),accepted=sum(r['accepted'] for r in rows),
            preview=(run_dir/'identity_preview.jpg').relative_to(out).as_posix(),
            original=(run_dir/'source.png').relative_to(out).as_posix(),records=rows,
            identity_seconds=identity['total_seconds']))
    accepted=[r for f in frames for r in f['records'] if r['accepted']]
    count=sum(f['count'] for f in frames)
    summary=dict(completed_utc=datetime.now(timezone.utc).isoformat(),source_directory=str(source),images=len(frames),
        capture_group=group,capture_label=label,split_overlap_images=split_overlap,
        detections=count,accepted=len(accepted),unknown=count-len(accepted),accepted_fraction=len(accepted)/count if count else 0,
        predicted_names=dict(Counter(r['hero_name'] for r in accepted).most_common()),
        frames_with_names=sum(f['accepted']>0 for f in frames),
        exact_overlap_images=len({r['path'] for r in audit['exact_overlap']}),near_overlap_images=len({r['path'] for r in audit['near_overlap']}),
        detection_wall_seconds=detection_seconds,identity_worker_seconds=identities['total_seconds'],
        total_wall_seconds=time.perf_counter()-start,accuracy=None,precision=None,recall=None,ground_truth_available=False,
        training_performed=False,thresholds_changed=False,independent_game_proven=False,
        model_version=model_dir.name,model_directory=str(model_dir),
        evaluation_kind='new_capture_frozen_model_run',predictions_are_not_ground_truth=True)
    write_json(out/'results.json',dict(summary=summary,frames=frames))
    assert all(sha256(p)==digest for p,digest in baseline.items()),'Frozen artifacts changed'
    assert all(sha256(r['path'])==r['sha256'] for r in audit['images']),'Raw source changed'
    write_json(out/'verification.json',dict(source_images_unchanged=len(files),frozen_artifacts_unchanged=len(baseline),
        all_images_processed=True,all_detection_identity_ids_match=True,predictions_are_not_ground_truth=True,
        expected_crop_count=count,excluded_from_training=split_overlap['train']==0,split_overlap_images=split_overlap))
    build_report(out,summary,frames,model)
    print(json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--model-directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.model_directory,a.output)
