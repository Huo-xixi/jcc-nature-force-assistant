"""Build an offline capture review package and verify every saved crop."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import html
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

from vision.auto_identity.capture_test import build_report
from vision.piece_pipeline.common import PROJECT, read_json, sha256, write_csv, write_json


STYLE = """[hidden]{display:none!important}*{box-sizing:border-box}body{margin:0;background:#f5f5f3;color:#171717;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif}header,main{max-width:1440px;margin:auto;padding:24px}header{border-bottom:2px solid #111}h1{font-size:28px;margin:0 0 8px}h2{font-size:20px}p{margin:8px 0}a{color:inherit;text-underline-offset:4px}table{width:100%;border-collapse:collapse;background:#fff}td,th{border:1px solid #ddd;padding:12px;text-align:left}section{margin:24px 0}.muted{color:#666}button,input,select{font:inherit;padding:8px;border:1px solid #aaa;background:#fff;border-radius:4px}button{cursor:pointer}button.active{background:#171717;color:white}.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:14px 0}.layout{display:grid;grid-template-columns:230px minmax(0,1fr);gap:20px}nav{max-height:78vh;overflow:auto}nav button{display:block;width:100%;text-align:left;margin-bottom:6px}.content,.layout>aside{min-width:0}.preview{display:block;width:100%;background:#ddd}.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(175px,1fr));gap:12px}.card{background:#fff;border:1px solid #ddd;padding:12px}.card img{display:block;width:100%;height:155px;object-fit:contain}.card b,.card small{display:block}.card.pending{border-style:dashed}.evidence{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px}.evidence img{width:100%;display:block}@media(max-width:800px){header,main{padding:14px}.layout{grid-template-columns:minmax(0,1fr)}nav{display:flex;max-height:120px;overflow:auto;gap:8px}nav button{min-width:170px}table{font-size:12px}td,th{padding:6px}}"""

GALLERY_JS = r"""
const data=__DATA__;let selected=0;const $=s=>document.querySelector(s);
const isStrict=r=>r.accepted&&r.score>=0.88;
function named(r){return $('#mode').value==='baseline'?r.accepted:$('#mode').value==='candidate'?r.score>=0.65&&!!r.candidate_name:isStrict(r)}
function render(){const f=data.frames[selected],mode=$('#mode').value;
$('#frame-title').textContent=f.name+' · '+f.records.length+' 个检测框';
$('#preview').src=f.preview;$('#preview').alt=f.name+' 检测编号';$('#original').href=f.original;
$('#cards').replaceChildren();let shown=0;
for(const r of f.records){const ok=named(r),filter=$('#filter').value;if(filter==='named'&&!ok||filter==='unknown'&&ok)continue;
const card=document.createElement('article');card.className='card'+(ok?'':' pending');card.dataset.number=r.number;
const im=document.createElement('img');im.src=r.crop;im.alt='棋子 '+r.number;
const b=document.createElement('b');b.textContent='#'+r.number+' '+(ok?(mode==='candidate'?r.candidate_name+'（候选）':r.hero_name):'unknown');
const score=document.createElement('small');score.textContent='相似度 '+r.score.toFixed(3)+' · 检测 '+r.detection_confidence.toFixed(3);
const detail=document.createElement('small');detail.textContent='第二来源 '+r.reference_similarity.toFixed(3)+' · 差值 '+r.margin.toFixed(3);
card.append(im,b,score,detail);$('#cards').append(card);shown++}
$('#count').textContent='当前帧显示 '+shown+' / '+f.records.length+' 个裁剪';
document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('active',i===selected));
$('#meaning').textContent=mode==='candidate'?'候选展示：相似度 ≥0.65；可包含未通过严格规则的猜测，尚待核实。':mode==='baseline'?'原始规则：模型固定阈值 0.85，并检查第二来源、候选差值和三位置一致性。':'保守规则：先通过原始规则，再要求相似度 ≥0.88，沿用上一轮的筛选门槛。';
}
data.frames.forEach((f,i)=>{const b=document.createElement('button');b.textContent=f.name+' · '+f.records.length+' 框';b.onclick=()=>{selected=i;render()};$('#frames').append(b)});
$('#mode').onchange=render;$('#filter').onchange=render;
$('#search').oninput=()=>document.querySelectorAll('nav button').forEach((b,i)=>b.hidden=!data.frames[i].name.includes($('#search').value));
$('#prev').onclick=()=>{selected=Math.max(0,selected-1);render()};$('#next').onclick=()=>{selected=Math.min(data.frames.length-1,selected+1);render()};render();
"""


def gallery(root, group, payload):
    prefix=f'frozen/{group}/'
    frames=[]
    for frame in payload['frames']:
        item=dict(frame,preview=prefix+str(Path(frame['preview']).with_name('preview.jpg')).replace('\\','/'),original=prefix+frame['original'])
        item['records']=[dict(record,crop=prefix+record['crop']) for record in frame['records']]
        frames.append(item)
    label=payload['summary']['capture_label']
    script=GALLERY_JS.replace('__DATA__',json.dumps(dict(frames=frames),ensure_ascii=False).replace('<','\\u003c'))
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{label}处理结果</title><style>{STYLE}</style><header><a href="index.html">← 返回两批汇总</a><h1>{label}逐帧结果</h1><p>检测框及身份均为模型预测，尚无完整人工真值。</p></header><main><div class="toolbar"><label>显示规则 <select id="mode"><option value="strict">保守规则 ≥0.88</option><option value="baseline">原始规则 ≥0.85</option><option value="candidate">候选展示 ≥0.65</option></select></label><label>棋子筛选 <select id="filter"><option value="all">全部裁剪</option><option value="named">当前规则有名字</option><option value="unknown">unknown</option></select></label><button id="prev">上一帧</button><button id="next">下一帧</button></div><p id="meaning"></p><div class="layout"><aside><input id="search" placeholder="搜索帧号" aria-label="搜索帧号"><nav id="frames"></nav></aside><div class="content"><h2 id="frame-title"></h2><p><a id="original" target="_blank">查看原始画面副本</a> · 画面框号对应下方裁剪；框色只表示定位。</p><img id="preview" class="preview"><p id="count"></p><div id="cards" class="cards"></div></div></div></main><script>{script}</script></html>'''
    (root/f'{group}.html').write_text(page,encoding='utf-8')


def verify(root, payloads):
    checks=Counter();errors=[];referenced=set()
    snapshot=root/'reference_protection_snapshot.json'
    if snapshot.is_file():
        for record in read_json(snapshot):
            if sha256(record['path'])!=record['sha256']:errors.append(f"Reference or review ledger changed: {record['path']}")
            checks['reference_snapshot_hashes']+=1
    for group,payload in payloads.items():
        folder=root/'frozen'/group
        frozen=read_json(folder/'frozen_model.json')
        for path,digest in frozen['hashes'].items():
            if sha256(path)!=digest:errors.append(f'Frozen model changed: {path}')
            checks['frozen_artifact_hashes']+=1
        for frame in payload['frames']:
            source=Path(frame['source']);original=folder/frame['original']
            if sha256(source)!=frame['source_sha256']:errors.append(f'Source hash changed: {source}')
            with Image.open(source) as im:actual=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
            with Image.open(original) as im:copy=np.asarray(im.convert('RGB'))
            if not np.array_equal(actual,copy):errors.append(f'Source pixel mismatch: {source}')
            checks['source_images_unchanged']+=1
            with Image.open(folder/frame['preview']) as im:im.verify()
            metadata=read_json(original.parent/'detections.json')
            raw={r['id']:r for r in metadata['records']}
            if frame['count']!=len(frame['records']):errors.append(f'Frame count mismatch: {source}')
            for record in frame['records']:
                crop=folder/record['crop'];referenced.add(crop.resolve())
                x1,y1,x2,y2=record['xyxy'];height,width=actual.shape[:2]
                if not(0<=x1<x2<=width and 0<=y1<y2<=height):errors.append(f'Out of bounds: {crop}');continue
                with Image.open(crop) as im:cropped=np.asarray(im.convert('RGB'))
                if not np.array_equal(cropped,actual[y1:y2,x1:x2]):errors.append(f'Crop pixels mismatch: {crop}')
                if sha256(crop)!=raw[record['id']]['crop_sha256']:errors.append(f'Crop hash mismatch: {crop}')
                checks['crops_pixel_and_hash_verified']+=1
        total=sum(len(f['records']) for f in payload['frames'])
        accepted=sum(bool(r['accepted']) for f in payload['frames'] for r in f['records'])
        if total!=payload['summary']['detections'] or accepted!=payload['summary']['accepted']:errors.append(f'Summary mismatch: {group}')
    saved={p.resolve() for p in (root/'frozen').glob('capture*/runs/*/crops/*.png')}
    if saved!=referenced:errors.append('Saved and referenced crop paths differ')
    report=dict(passed=not errors,checks=dict(checks),saved_crops=len(saved),errors=errors,
                predictions_are_not_ground_truth=True,training_performed=False)
    write_json(root/'verification.json',report)
    if errors:raise ValueError('Delivery integrity failed: '+repr(errors[:5]))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args();root=args.directory.resolve()
    source_summary=read_json(root/'frozen/summary.json')
    scenes=read_json(root/'scene_review.json')['captures'] if (root/'scene_review.json').is_file() else {}
    payloads={s['capture_group']:read_json(root/'frozen'/s['capture_group']/'results.json') for s in source_summary['captures']}
    summaries=[];review=[]
    for group,payload in payloads.items():
        folder=root/'frozen'/group
        for module,subdir,extra in (
            ('apply_identity_threshold','conservative',['--score','0.88']),
            ('build_candidate_display','candidates',['--score','0.65']),
            ('temporal_consensus','temporal',[])):
            subprocess.run([sys.executable,'-m','scripts.next_stage.'+module,'--results',str(folder/'results.json'),
                            '--output',str(root/subdir/group),*extra],cwd=PROJECT,check=True,capture_output=True)
        model=read_json(folder/'frozen_model.json')['configuration']
        build_report(folder,payload['summary'],payload['frames'],model)
        gallery(root,group,payload)
        rows=[r for f in payload['frames'] for r in f['records']]
        summary=dict(payload['summary'],conservative_accepted=sum(r['accepted'] and r['score']>=.88 for r in rows),
                     candidate_count=sum(bool(r.get('candidate_name')) and r['score']>=.65 for r in rows),
                     temporal_consensus_tracks=read_json(root/'temporal'/group/'temporal_consensus.json')['temporal_consensus_tracks'])
        summaries.append(summary)
        for f in payload['frames']:
            scene_flags=[kind for kind,numbers in scenes.get(group,{}).items() if int(Path(f['name']).stem.rsplit('_',1)[1]) in numbers]
            review.append(dict(capture=group,frame=f['name'],source=f['source'],source_sha256=f['source_sha256'],
                               predicted_boxes=f['count'],status='NEEDS_HUMAN_BOX_REVIEW',human_approved=False,
                               training_eligible=False,split=None,identity_ground_truth=False,
                               scene_review=scene_flags or ['not_scene_shortlisted'],
                               reason='model_predictions_only; full-image geometry, completeness and identities unconfirmed'))
    audit=read_json(root/'frozen/input_audit.json')
    quality={group:read_json(root/'quality'/group/'audit/summary.json') for group in payloads}
    similarities={group:read_json(root/'quality'/group/'similarity.json')['candidate_pair_count'] for group in payloads}
    verified=verify(root,payloads)
    write_csv(root/'待人工复核图片清单.csv',review)
    write_csv(root/'备战场景候选清单.csv',[r for r in review if 'preparation_shortlist' in r['scene_review']])
    result=dict(created_local=datetime.now().astimezone().isoformat(),captures=summaries,images=len(review),
                detections=sum(s['detections'] for s in summaries),conservative_accepted=sum(s['conservative_accepted'] for s in summaries),
                candidate_count=sum(s['candidate_count'] for s in summaries),quality=quality,
                near_duplicate_groups=len(audit['near_duplicate_groups']),roi_similarity_candidate_pairs=similarities,
                ground_truth_available=False,training_performed=False,verified=verified['passed'])
    write_json(root/'summary.json',result)
    title='第'+'、'.join(s['capture_group'][7:] for s in summaries)+'次采集数据处理'
    lines=[f'# {title}报告','',f'处理时间：{result["created_local"]}。',
           '', '沿用第11次的冻结模型、参考库及原始规则。另提供上一轮已采用的相似度 ≥0.88 保守筛选和 ≥0.65 候选展示；没有按本次结果选择阈值。','',
           '| 采集 | 图片 | 检测框 | 原始规则名字 | 保守规则名字 | 候选展示 |', '|---|---:|---:|---:|---:|---:|']
    for s in summaries:lines.append(f"| {s['capture_label']} | {s['images']} | {s['detections']} | {s['accepted']}（{s['accepted_fraction']:.2%}） | {s['conservative_accepted']}（{s['conservative_accepted']/s['detections'] if s['detections'] else 0:.2%}） | {s['candidate_count']}（{s['candidate_count']/s['detections'] if s['detections'] else 0:.2%}） |")
    lines += ['', '上述比例以每帧检测框为分母，连续帧会重复计算同一棋子。候选和名字输出比例均不是准确率，所有名称尚待核实。','',
              f"共 {len(review)} 张均可读取；全图近重复候选 {len(audit['near_duplicate_groups'])} 组、{len(audit['near_duplicate_pairs'])} 对；棋盘/备战席分区域检查得到 {json.dumps(similarities,ensure_ascii=False)} 对候选。这是两种不同的启发式检查，不能直接相加。所有原图保留。",'',
              f"与第8至11次检查的图片数量：{json.dumps(audit['previous_capture_images_checked'],ensure_ascii=False)}；命中新图 {len({r['path'] for r in audit['previous_capture_overlap']})} 张。第1至7次及冻结分区交集见 frozen 各批 input_audit.json 和 results.json。未发现重复不能证明对局独立。",'',
              '智能体已浏览两批全部缩略总览，初筛出备战场景候选，名单见 备战场景候选清单.csv；仅判断场景，不代表整图框标注已批准。画面包含备战、战斗、选强化/道具界面、选秀以及黑屏过渡。战斗特效、召唤物和界面可能影响检测，全部图片列入待人工复核清单，未分配 train/val。','',
              '身份输出抽样中发现外观差异较大的同名候选，部分框包含血条、装备图标，详见 frozen 各批 visual_findings.json（若存在）。这些属于智能体目视疑点，没有据此推断真实身份或修改标签。','',
              '时序分析使用相邻文件的空间与特征关联，提供预测支持证据；文件名顺序不证明真实时间间隔，轨迹数量不等于独立英雄数量。','',
              f"完整性核验通过：{verified['checks']['source_images_unchanged']} 张原图哈希和副本像素一致；{verified['checks'].get('crops_pixel_and_hash_verified',0)} 个裁剪逐个通过坐标范围、原图像素和 SHA256 检查；冻结模型文件哈希一致。",'',
              '打开 index.html 查看汇总，再进入各批逐帧页面。页面支持三套显示规则、unknown 筛选和帧号搜索，离线可用。保留完整目录以维持图片链接。', '',
              '原始数据、旧标签和历史权重保留。本次未训练，未将预测写入人工审核记录或真实标签。游戏赛季沿用项目已有资料，本轮没有自动验证安装补丁。','']
    (root/'处理报告.md').write_text('\n'.join(lines),encoding='utf-8')
    table=''.join(f"<tr><td><a href='{s['capture_group']}.html'>{s['capture_label']}</a></td><td>{s['images']}</td><td>{s['detections']}</td><td>{s['accepted']} / {s['accepted_fraction']:.2%}</td><td>{s['conservative_accepted']} / {s['conservative_accepted']/s['detections'] if s['detections'] else 0:.2%}</td><td>{s['candidate_count']} / {s['candidate_count']/s['detections'] if s['detections'] else 0:.2%}</td></tr>" for s in summaries)
    evidence=''.join(f"<article><h2>{s['capture_label']}质量检查</h2><p>{s['images']} 张可读；分区域相似候选 {similarities[s['capture_group']]} 对。</p><a href='quality/{s['capture_group']}/audit/integrity.csv'>图片质量清单</a> · <a href='quality/{s['capture_group']}/similarity.json'>相似帧证据</a><p>原始缩略图总览：</p>"+''.join(f"<a href='{p.relative_to(root).as_posix()}'>{html.escape(p.stem)}</a>　" for p in sorted((root/'quality'/s['capture_group']/'audit/overview').glob('*.jpg')))+"</article>" for s in summaries)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}结果</title><style>{STYLE}</style><header><h1>{title}结果</h1><p>{len(review)} 张截图 · {result['detections']} 个检测框 · 原图全部保留</p></header><main><p>点击采集名称查看逐帧检测、裁剪和身份候选。所有名称为模型预测；以下比例均为输出覆盖率。</p><section><table><thead><tr><th>采集</th><th>图片</th><th>检测框</th><th>原始规则 ≥0.85</th><th>保守规则 ≥0.88</th><th>候选展示 ≥0.65</th></tr></thead><tbody>{table}</tbody></table></section><p>原始与保守规则还检查第二来源、候选差值和三位置一致性。候选展示只筛选相似度，可能包含错误名称。</p><p>没有完整人工身份真值，尚不能计算准确率。全部 {len(review)} 张仍待人工逐框审核，未并入训练。</p><section><a href="处理报告.md">完整处理报告</a> · <a href="待人工复核图片清单.csv">待复核图片</a> · <a href="备战场景候选清单.csv">备战场景初筛</a> · <a href="frozen/输入图片清单.csv">输入哈希清单</a> · <a href="frozen/相似帧候选清单.csv">全图相似帧</a> · <a href="verification.json">完整性核验</a></section><div class="evidence">{evidence}</div><section><h2>输入抽样预览</h2><img style="max-width:100%" src="frozen/输入截图抽样预览.jpg" alt="两批原始截图抽样"></section></main></html>'''
    (root/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps(dict(images=result['images'],detections=result['detections'],conservative_accepted=result['conservative_accepted'],candidate_count=result['candidate_count'],verified=result['verified']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
