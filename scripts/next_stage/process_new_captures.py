"""Audit new raw capture folders and run frozen detection/identity inference.

Writes only a fresh artifact directory. Predictions never enter training or review ledgers.
"""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import html
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont

from vision.piece_pipeline.common import PROJECT,sha256,write_json,write_csv,IMAGE_EXT,capture_group
from vision.auto_identity.catalog import read
from vision.auto_identity.identity_experiment import image_signature,near_pairs,connected_components
from vision.auto_identity.capture_test import run as infer

def audit(sources,out,model):
    rows=[];signatures=[];errors=[]
    for source in sources:
        for p in sorted(source.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXT:continue
            try:
                with Image.open(p) as im:im.verify()
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');width,height=im.size
                    gray=np.asarray(im.resize((320,180)).convert('L'))
                sig=image_signature(p,(128,72));signatures.append(sig)
                rows.append(dict(path=str(p),capture=capture_group(p),filename=p.name,
                    sha256=sha256(p),pixel_sha256=sig['pixels'],width=width,height=height,
                    laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var()),
                    mean_brightness=float(gray.mean()),has_adjacent_yolo_label=p.with_suffix('.txt').is_file(),
                    duplicate_group=None,flags=[],status='unlabeled_inference_only'))
            except Exception as e:errors.append(dict(path=str(p),error=str(e)))
    if not rows:raise ValueError('No valid input images')
    pairs=near_pairs(signatures,.025,.02)
    components=connected_components(len(rows),pairs)
    duplicate_groups=[]
    for c in components:
        if len(c)<2:continue
        gid=f'D{len(duplicate_groups)+1:04d}'
        representative=min(c,key=lambda i:(-rows[i]['laplacian_variance'],rows[i]['path']))
        duplicate_groups.append(dict(id=gid,members=[rows[i]['path'] for i in c],
            captures=sorted({rows[i]['capture'] for i in c}),suggested_representative=rows[representative]['path'],
            note='Connected visual similarity component; audit only, no source removal'))
        for i in c:
            rows[i]['duplicate_group']=gid
            rows[i]['flags'].append('similar_frame_representative' if i==representative else 'similar_frame_alternative')
    # The inference runner checks captures 1-7 and all frozen partitions.
    # Check the intervening completed captures here as well.
    previous_results=[PROJECT/'artifacts'/relative/'results.json' for relative in (
        'capture8_test_20261117_v1', 'captures9_10_20261120_v1/capture9',
        'captures9_10_20261120_v1/capture10', 'capture11_direct_20261124_v4')]
    incoming={r['path'] for r in rows};cross_previous=[];previous_checked={}
    bits=np.stack([s['bits'] for s in signatures])
    for previous_result in previous_results:
        if not previous_result.is_file():continue
        previous=read(previous_result)
        if any(f['source'] in incoming for f in previous['frames']):continue
        previous_group=previous['summary'].get('capture_group') or capture_group(previous['frames'][0]['source'])
        checked=0
        for f in previous['frames']:
            p=previous_result.parent/f['original']
            if not p.is_file():continue
            s=image_signature(p,(128,72));checked+=1
            for i in np.flatnonzero(np.count_nonzero(bits!=s['bits'],axis=1)<=4):
                t=signatures[i]
                if abs(np.log(s['aspect']/t['aspect']))>.02:continue
                mae=float(np.mean(np.abs(s['thumb']-t['thumb'])))
                if mae<=.025:cross_previous.append(dict(path=rows[i]['path'],previous=f['source'],
                    previous_capture=previous_group,mae=mae,
                    exact_file_match=rows[i]['sha256']==f['source_sha256']))
        previous_checked[previous_group]=checked
    cross8=[r for r in cross_previous if r['previous_capture']=='capture8']
    cross8paths={p['path'] for p in cross8}
    crosspaths={p['path'] for p in cross_previous}
    for r in rows:
        if r['path'] in cross8paths:r['flags'].append('near_overlap_capture8')
        if r['path'] in crosspaths:r['flags'].append('near_overlap_completed_captures_8_to_11')
        if r['mean_brightness']<8 or r['mean_brightness']>247:r['flags'].append('extreme_brightness_review')
        if r['laplacian_variance']<15:r['flags'].append('low_detail_review')
        if r['width']<640 or r['height']<360:r['flags'].append('small_resolution_review')
    bybytes=defaultdict(list);bypixels=defaultdict(list)
    for r in rows:bybytes[r['sha256']].append(r['path']);bypixels[r['pixel_sha256']].append(r['path'])
    report=dict(created_utc=datetime.now(timezone.utc).isoformat(),files=len(rows),per_capture=dict(Counter(r['capture'] for r in rows)),
        sizes=dict(Counter(f"{r['width']}x{r['height']}" for r in rows)),errors=errors,
        exact_duplicate_groups=[v for v in bybytes.values() if len(v)>1],pixel_duplicate_groups=[v for v in bypixels.values() if len(v)>1],
        near_duplicate_groups=duplicate_groups,near_duplicate_pairs=[dict(a=rows[i]['path'],b=rows[j]['path'],mae=mae) for i,j,mae in pairs],
        capture8_near_overlap=cross8,previous_capture_overlap=cross_previous,
        previous_capture_images_checked=previous_checked,images=rows,source_files_modified=False,
        season='自然之力',season_basis='prior user confirmation; current captures not independently version-verified',
        training_performed=False,independent_game_proven=False,
        duplicate_method='pHash Hamming <=4 and 128x72 RGB MAE <=0.025; connected groups are review proposals, not automatic deletions')
    write_json(out/'input_audit.json',report)
    write_csv(out/'输入图片清单.csv',rows)
    write_csv(out/'相似帧候选清单.csv',[dict(group=g['id'],capture=capture_group(p),path=p,representative=p==g['suggested_representative']) for g in duplicate_groups for p in g['members']],['group','capture','path','representative'])
    # An actual sample montage, useful to inspect version/resolution and frame contents.
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    selected=[]
    for capture in sorted({r['capture'] for r in rows},key=lambda s:int(s[7:])):
        part=[r for r in rows if r['capture']==capture]
        selected.extend(part[i] for i in np.linspace(0,len(part)-1,6,dtype=int))
    sheet=Image.new('RGB',(1280,math.ceil(len(selected)/4)*220),'white');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(selected):
        with Image.open(r['path']) as im:tile=ImageOps.contain(im.convert('RGB'),(310,177))
        x=(i%4)*320;y=(i//4)*220;sheet.paste(tile,(x,y+30));draw.text((x+5,y+3),f"{r['capture']} {r['filename']}",font=font,fill='black')
    sheet.save(out/'输入截图抽样预览.jpg',quality=94)
    print(json.dumps(dict(stage='input_audit',files=len(rows),errors=len(errors),near_groups=len(duplicate_groups),near_pairs=len(pairs),sizes=report['sizes']),ensure_ascii=True),flush=True)
    if errors:raise ValueError('Corrupt input images found; see input_audit.json before running inference')
    return report

def export_details(folder,audit):
    result=read(folder/'results.json');rows=[]
    flags={r['path']:r for r in audit['images']}
    for f in result['frames']:
        for r in f['records']:
            rows.append(dict(capture=result['summary']['capture_group'],frame=f['name'],source=f['source'],
                number=r['number'],crop=str(folder/r['crop']),xyxy=r['xyxy'],
                hero_name=r['hero_name'],candidate_name=r['candidate_name'],accepted=r['accepted'],
                detection_confidence=r['detection_confidence'],score=r['score'],second_source=r['reference_similarity'],margin=r['margin'],
                agreeing_views=r.get('agreeing_views'),duplicate_group=flags[f['source']]['duplicate_group'],
                identity_origin='model_prediction',is_ground_truth=False,training_eligible=False))
    fields=list(rows[0]) if rows else ['capture','frame','number','hero_name']
    write_csv(folder/'全部棋子预测清单.csv',rows,fields)
    write_csv(folder/'unknown待处理清单.csv',[r for r in rows if not r['accepted']],fields)
    write_csv(folder/'名字输出待核实清单.csv',[r for r in rows if r['accepted']],fields)
    # Deterministic low/median/high similarity examples for each predicted name.
    byname=defaultdict(list)
    for r in rows:
        if r['accepted']:byname[r['hero_name']].append(r)
    examples=[]
    for name,part in sorted(byname.items()):
        part.sort(key=lambda r:r['score'])
        examples.extend(part[i] for i in sorted({0,len(part)//2,len(part)-1}))
    if examples:
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
        sheet=Image.new('RGB',(6*210,((len(examples)+5)//6)*240),'#ffffff');draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(examples):
            with Image.open(r['crop']) as im:tile=ImageOps.contain(im.convert('RGB'),(194,165))
            x=i%6*210;y=i//6*240;sheet.paste(tile,(x+(210-tile.width)//2,y+5))
            draw.text((x+8,y+174),f"{r['hero_name']} {r['score']:.3f}",font=font,fill='black')
            draw.text((x+8,y+201),f"{r['frame'][6:11]} #{r['number']}",font=font,fill='black')
        sheet.save(folder/'名字输出抽样_预测待核实.jpg',quality=94)
    return result

def finish(out,audit,results):
    summary=[r['summary'] for r in results]
    title='第'+'、'.join(str(int(s['capture_group'][7:])) for s in summary)+'次采集处理'
    thresholds=read(out/summary[0]['capture_group']/'frozen_model.json')['configuration']['threshold']
    allold=set()
    for s in summary:
        folder=out/s['capture_group']
        prior=read(folder/'input_audit.json')
        for r in prior['exact_overlap']+prior['near_overlap']:allold.add(r['path'])
    for r in audit['images']:
        if r['path'] in allold:r['flags'].append('overlap_previous_captures_1_to_7')
    write_csv(out/'数据使用建议清单.csv',[dict(path=r['path'],capture=r['capture'],flags=r['flags'],duplicate_group=r['duplicate_group'],
        recommendation='hold_for_duplicate_review' if r['flags'] else 'keep_for_frozen_evaluation',
        training_eligible=False,identity_truth=False) for r in audit['images']])
    table='\n'.join(f"| 第{int(s['capture_group'][7:])}次 | {s['images']} | {s['detections']} | {s['accepted']} | {s['unknown']} | {s['accepted_fraction']:.2%} |" for s in summary)
    total=sum(s['detections'] for s in summary);accepted=sum(s['accepted'] for s in summary)
    diff=dict(source_images_added_to_training=0,original_images_modified=0,original_labels_modified=0,
        model_weights_modified=0,review_ledger_modified=0,
        artifact_directories_created=[str(out)]+[str(out/s['capture_group']) for s in summary])
    write_json(out/'处理差异.json',diff)
    report=f'''# {title}报告

处理时间：{datetime.now().astimezone().isoformat()}。使用冻结的 YOLOv8n best.pt 与 identity_optimized_20261117_v5 参考匹配模型，未训练、未调阈值。

| 采集 | 截图 | 检测框 | 名字输出 | unknown | 名字输出比例 |
|---|---:|---:|---:|---:|---:|
{table}

合计 {len(audit['images'])} 张，{total} 个检测框，{accepted} 次名字输出。比例按检测框次数计算，同一棋子会在多帧重复出现。没有完整真实身份标签，不能计算或宣称准确率、精确率、召回率。

## 数据检查

图片读取失败 {len(audit['errors'])} 张。分辨率：{json.dumps(audit['sizes'],ensure_ascii=False)}。
两批内部及相互之间完全相同文件组 {len(audit['exact_duplicate_groups'])} 个、像素相同组 {len(audit['pixel_duplicate_groups'])} 个，疑似相似帧组 {len(audit['near_duplicate_groups'])} 个（直接匹配对 {len(audit['near_duplicate_pairs'])} 对）。组通过连接合并，组内不保证任意两张都直接满足阈值。仅提供候选代表，不删除任何帧。
与第1至7次相同/近重复源图命中 {len(allold)} 张，与已完成第8至11次疑似近重复源图命中 {len({r['path'] for r in audit['previous_capture_overlap']})} 张。历史检查数量：{json.dumps(audit['previous_capture_images_checked'],ensure_ascii=False)}。各批旧分区交集详见各 capture 子目录的 input_audit.json、results.json。未检测到重复也不能证明是独立对局。赛季沿用此前用户确认的自然之力，本次未自动验证版本。

## 结果与后续使用

打开 index.html 后选择一批，可浏览每一帧的完整检测图、裁剪图、候选与分数，并筛选名字或 unknown。每批保存全部记录 CSV、unknown清单、名字输出待核实清单、模型快照、特征缓存和校验日志。
名字参考库当前覆盖28类，接受条件仍为最佳相似度≥{thresholds['score']}、不同原图第二来源≥{thresholds['support']}、不同英雄差值≥{thresholds['margin']}，加上三位置一致性。所有名字均为预测，不是新标注。不因新数据表现调整模型。
本次将新数据保留为冻结模型评估数据，没有并入训练或原身份审核库。若以后要用作训练，需要先建立可靠标签并另留独立评估对局。

## 文件保护

原图、原标签、历史权重与审核记录保持原样。处理差异见 处理差异.json，逐批哈希验证见 verification.json。新建的是推理产物，YOLO检测框也未作为人工标注发布。
'''
    (out/(title+'报告.md')).write_text(report,encoding='utf-8')
    links=''.join(f'<tr><td><a href="{s["capture_group"]}/{s["capture_label"]}测试.html">{s["capture_label"]}</a></td><td>{s["images"]}</td><td>{s["detections"]}</td><td>{s["accepted"]}</td><td>{s["unknown"]}</td><td>{s["accepted_fraction"]:.2%}</td></tr>' for s in summary)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}结果</title><style>body{{font:18px/1.8 system-ui,'Microsoft YaHei';max-width:1100px;margin:48px auto;padding:0 24px;color:#111;background:#fff}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:12px;text-align:left}}a{{color:#145a93}}img{{max-width:100%}}</style><h1>{title}结果</h1><p>YOLOv8n 定位与裁剪，冻结优化版身份匹配。点击采集名称查看逐帧结果。</p><table><tr><th>采集</th><th>截图</th><th>检测框</th><th>名字输出</th><th>unknown</th><th>输出比例</th></tr>{links}</table><p>所有名字均为模型预测。输出比例不是准确率，未将预测写为真实标签或并入训练。</p><p>完整性检查：{len(audit['images'])}张可读，{len(audit['errors'])}张异常。相似帧候选{len(audit['near_duplicate_groups'])}组，保留全部原图。</p><p><a href="输入图片清单.csv">输入清单</a>　<a href="相似帧候选清单.csv">相似帧候选</a>　<a href="数据使用建议清单.csv">使用建议</a></p><img src="输入截图抽样预览.jpg" alt="实际采集截图抽样"></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    write_json(out/'summary.json',dict(captures=summary,input_images=len(audit['images']),total_detections=total,accepted=accepted,ground_truth_available=False,diff=diff))
    unchanged=all(sha256(r['path'])==r['sha256'] for r in audit['images'])
    assert unchanged
    write_json(out/'verification.json',dict(all_source_images_unchanged=unchanged,source_count=len(audit['images']),predictions_not_training_labels=True,training_started=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',action='append',type=Path)
    p.add_argument('--model-directory',type=Path,default=PROJECT/'artifacts/identity_optimized_20261117_v5')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    sources=a.source or [PROJECT.parent/'jcc 截图/VideoRecords/第九次采集/frames_9',PROJECT.parent/'jcc 截图/VideoRecords/第十次采集/frames_10']
    if out.exists():raise FileExistsError('Choose a fresh output directory')
    out.mkdir(parents=True)
    audit_data=audit(sources,out,a.model_directory)
    results=[]
    for source in sources:
        folder=out/capture_group(source)
        print('Processing '+capture_group(source),flush=True)
        infer(source,a.model_directory,folder)
        results.append(export_details(folder,audit_data))
    finish(out,audit_data,results)
    print('COMPLETE '+str(out),flush=True)

if __name__=='__main__':main()
