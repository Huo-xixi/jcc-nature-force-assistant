"""Freeze captures 11/12 as an observed evaluation set and replay cached identity features."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.next_stage.finalize_capture_batch import STYLE, gallery
from vision.piece_pipeline.common import PROJECT, read_json, sha256, write_csv, write_json


ROOT = PROJECT / 'artifacts/captures11_12_test_20261126_v1'
INPUTS = {
    'capture11': PROJECT / 'artifacts/capture11_direct_20261124_v4',
    'capture12': PROJECT / 'artifacts/captures12_13_20261126_v1/frozen/capture12',
}
MODEL = PROJECT / 'artifacts/identity_optimized_20261117_v5'
YOLO = PROJECT / 'artifacts/yolo_capture45_merged/releases/20261103T161110Z_3a554880/delivery/reviewed_yolo'
WORKER = Path('D:/创新实践课程/TFT-Copilot-Test/.venv/Scripts/python.exe')


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()


def pixel_hash(array):
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def sample_sheet(folder, group, payload):
    by_name = defaultdict(list)
    for f in payload['frames']:
        for r in f['records']:
            if r['accepted']:
                by_name[r['hero_name']].append((f, r))
    samples = []
    for name in sorted(by_name):
        rows = sorted(by_name[name], key=lambda pair: pair[1]['score'])
        for index in sorted({0, len(rows)//2, len(rows)-1}):
            samples.append(rows[index])
    cols, cellw, cellh = 6, 180, 193
    canvas = Image.new('RGB', (cols*cellw, 64 + ((len(samples)+cols-1)//cols)*cellh), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
    draw.text((12, 10), f'{group} 名字输出抽样（模型预测，非真值）', font=font, fill='black')
    evidence = []
    for i, (f, r) in enumerate(samples):
        x, y = i % cols*cellw, 64 + i//cols*cellh
        with Image.open(folder/r['crop']) as im:
            tile = ImageOps.contain(im.convert('RGB'), (164, 125))
            canvas.paste(tile, (x+(cellw-tile.width)//2, y))
        draw.text((x+6,y+128), f"{r['hero_name']} · {r['score']:.3f}",font=font,fill='black')
        draw.text((x+6,y+150), f"{Path(f['name']).stem} #{r['number']}",font=font,fill='black')
        evidence.append(dict(capture=group,frame=f['name'],number=r['number'],prediction=r['hero_name'],score=r['score']))
    canvas.save(ROOT/f'{group}_名字输出抽样.jpg',quality=92)
    return evidence


def add_visual_findings():
    """Attach observed visual concerns; these are not identity labels."""
    cases = [
        dict(capture='capture12',pairs=[('frame_00037.jpg',1),('frame_00074.jpg',10)],
             observation='两处橙色人形持武器目标外观相近，分别被输出为克格莫和韦鲁斯，疑似身份混淆；真实身份待人工核实。'),
        dict(capture='capture12',pairs=[('frame_00098.jpg',7),('frame_00109.jpg',14)],
             observation='两处灰紫色岩石状目标外观相近，分别被输出为沃里克和墨菲特；前者相似度仍达0.923，保守规则也会保留，需核实。'),
        dict(capture='capture12',pairs=[('frame_00121.jpg',11),('frame_00118.jpg',16)],
             observation='这些裁剪包含明显血条、装备图标或界面覆盖，可能干扰身份特征，框几何与身份均待复核。'),
    ]
    canvas = Image.new('RGB',(1080,3*300+60),'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    draw.text((16,12),'智能体目视疑点：以下名称均是模型输出，未改为真实标签',font=font,fill='black')
    for i,case in enumerate(cases):
        group=case['capture'];folder=ROOT/'frozen'/group
        payload=read_json(folder/'results.json');case['evidence']=[]
        case.update(status='NEEDS_HUMAN_REVIEW',reviewer='agent_visual_review',is_ground_truth=False,human_approved=False)
        for j,(name,number) in enumerate(case.pop('pairs')):
            f=next(f for f in payload['frames'] if f['name']==name)
            r=next(r for r in f['records'] if r['number']==number)
            x,y=20+j*530,70+i*300
            with Image.open(folder/r['crop']) as im:
                im=ImageOps.contain(im.convert('RGB'),(220,220));canvas.paste(im,(x,y))
            draw.text((x+230,y+30),f"{group} · #{number}",font=font,fill='black')
            draw.text((x+230,y+65),name,font=small,fill='black')
            draw.text((x+230,y+100),f"预测 {r['hero_name']}",font=font,fill='black')
            draw.text((x+230,y+135),f"相似度 {r['score']:.3f}",font=font,fill='black')
            case['evidence'].append(dict(frame=name,number=number,predicted_name=r['hero_name'],score=r['score'],
                                         crop=str((folder/r['crop']).resolve()),true_identity=None))
        line=case['observation']
        draw.text((20,y+225),line[:57],font=small,fill='black')
        if len(line)>57: draw.text((20,y+248),line[57:],font=small,fill='black')
    canvas.save(ROOT/'抽样疑点对照.jpg',quality=94)
    write_json(ROOT/'visual_findings.json',cases)
    report=ROOT/'测试报告.md'
    report.write_text(report.read_text(encoding='utf-8')+'\n## 智能体目视抽样疑点\n\n'+'\n\n'.join(c['observation'] for c in cases)+'\n\n参见 抽样疑点对照.jpg 和 visual_findings.json。这是疑点记录，不是人工真值，未据此调阈值或改写输出。\n',encoding='utf-8')
    index=ROOT/'index.html'
    section='''<section><h2>抽样疑点（待人工核实）</h2><p>可见相近外观被输出成不同名字，部分高相似度输出也需复核；裁剪中另有血条和装备图标。分数表示余弦相似度。</p><a href="visual_findings.json">逐项疑点记录</a><p><img style="max-width:100%" src="抽样疑点对照.jpg" alt="抽样疑点和预测名字对照"></p></section>'''
    index.write_text(index.read_text(encoding='utf-8').replace('<div class="evidence">',section+'<div class="evidence">'),encoding='utf-8')
    return cases


def main():
    started = time.perf_counter()
    ROOT.mkdir(parents=True, exist_ok=False)
    payloads = {g: read_json(p/'results.json') for g,p in INPUTS.items()}
    frozen = {g: read_json(p/'frozen_model.json') for g,p in INPUTS.items()}
    first = frozen['capture11']
    assert first['hashes'] == frozen['capture12']['hashes'], 'Model hashes differ'
    assert first['configuration'] == frozen['capture12']['configuration'], 'Model settings differ'
    protection = dict(first['hashes'])
    for p in [MODEL/'protected.json', PROJECT/'artifacts/identity_groups_20261117/reviews/events.jsonl',
              Path('D:/创新实践课程/runs/GoldenSpatulaAI/yolov8n_capture45_20261103T161110Z_3a554880/args.yaml'),YOLO/'data.yaml']:
        protection[str(p)] = sha256(p)
    for path,digest in protection.items():
        assert sha256(path) == digest, f'Frozen artifact changed: {path}'
    checks = Counter(frozen_artifacts=len(protection))
    manifest, cache_manifest, tasks, locations = [], [], [], []
    source_pixels, source_hashes = {}, {}
    all_crops = []
    for group,payload in payloads.items():
        folder = INPUTS[group]
        protection[str(folder/'results.json')] = sha256(folder/'results.json')
        expected_sources = {Path(f['source']).resolve() for f in payload['frames']}
        actual_sources = {p.resolve() for p in Path(payload['summary']['source_directory']).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}}
        assert actual_sources == expected_sources, f'Capture image inventory changed: {group}'
        for index,f in enumerate(payload['frames']):
            source = Path(f['source']); digest = sha256(source)
            assert digest == f['source_sha256'], f'Source changed: {source}'
            array = rgb(source)
            assert np.array_equal(array,rgb(folder/f['original'])), f'Copy differs: {source}'
            ph = pixel_hash(array)
            source_pixels.setdefault(ph,[]).append(str(source))
            source_hashes.setdefault(digest,[]).append(str(source))
            manifest.append(dict(capture=group,frame=f['name'],source=str(source),sha256=digest,
                                 rgb_sha256=ph,split='test_observed',human_approved=False,
                                 ground_truth_available=False,training_eligible=False))
            protection[str(source)] = digest
            raw = read_json((folder/f['original']).parent/'detections.json')
            raw_records = {r['id']:r for r in raw['records']}
            assert set(raw_records) == {r['id'] for r in f['records']}
            for key in ('preview','original'):
                with Image.open(folder/f[key]) as im: im.verify()
            for r in f['records']:
                crop = folder/r['crop']; x1,y1,x2,y2 = r['xyxy']
                assert 0 <= x1 < x2 <= array.shape[1] and 0 <= y1 < y2 <= array.shape[0]
                assert np.array_equal(rgb(crop),array[y1:y2,x1:x2]), f'Crop pixels differ: {crop}'
                assert sha256(crop) == raw_records[r['id']]['crop_sha256'], f'Crop hash differs: {crop}'
                assert r['xyxy'] == raw_records[r['id']]['xyxy']
                all_crops.append(crop)
                checks['crops_pixel_and_hash_verified'] += 1
            task = dict(image=str(folder/f['original']),records=[dict(id=r['id'],xyxy=r['xyxy']) for r in f['records']])
            if f['records']:
                cache = folder/'features'/f'{index:04d}.npz'
                with np.load(cache,allow_pickle=False) as data:
                    assert data['ids'].tolist() == [r['id'] for r in f['records']]
                    assert data['embeddings'].shape[0] == len(f['records'])
                    assert data['view_embeddings'].shape[:2] == (len(f['records']),3)
                    assert np.isfinite(data['embeddings']).all() and np.isfinite(data['view_embeddings']).all()
                task['features_input'] = str(cache)
                protection[str(cache)] = sha256(cache)
                cache_manifest.append(dict(capture=group,frame=f['name'],path=str(cache),sha256=protection[str(cache)],records=len(f['records'])))
            tasks.append(task);locations.append((group,index))
            checks['source_images_unchanged'] += 1
        print(f'{group}: sources, crops and feature IDs verified',flush=True)

    overlap = {'identity':{},'detector':{},'cross_capture_exact':[]}
    for split in ('train','calibration','evaluation','protected'):
        path = MODEL/f'{split}.json'; data = read_json(path)
        hashes = {r['source_sha256'] for r in data}
        overlaps = sorted(hashes & set(source_hashes))
        overlap['identity'][split] = dict(manifest=str(path),sha256=sha256(path),rows=len(data),source_images=len(hashes),
                                           matching_test_hashes=overlaps,matching_test_images=sum(len(source_hashes[h]) for h in overlaps))
        assert not overlaps, f'Identity partition overlap: {split}'
    detector_inventory = []
    for split in ('train','val'):
        paths = sorted(p for p in (YOLO/'images'/split).iterdir() if p.is_file())
        exact, pixels = [], []
        for p in paths:
            h = sha256(p); ph = pixel_hash(rgb(p))
            detector_inventory.append(dict(split=split,path=str(p),sha256=h,rgb_sha256=ph))
            if h in source_hashes: exact.append(str(p))
            if ph in source_pixels: pixels.append(str(p))
        overlap['detector'][split] = dict(images=len(paths),file_hash_matches=exact,decoded_pixel_matches=pixels)
        assert not exact and not pixels, f'Detector partition overlap: {split}'
    overlap['cross_capture_exact'] = [v for v in source_hashes.values() if len(v)>1]
    overlap['cross_capture_identical_pixels'] = [v for v in source_pixels.values() if len(v)>1]
    overlap['historical_near_overlap'] = {
        g:dict(previous_previews_checked=read_json(INPUTS[g]/'input_audit.json').get('previous_previews_checked'),
               exact_count=len(read_json(INPUTS[g]/'input_audit.json').get('exact_overlap',[])),
               near_count=len(read_json(INPUTS[g]/'input_audit.json').get('near_overlap',[])),
               reused_historical_audit=True) for g in INPUTS}
    overlap['independent_games_proven'] = False
    write_json(ROOT/'overlap_audit.json',overlap)
    write_json(ROOT/'detector_training_inventory.json',detector_inventory)
    write_json(ROOT/'test_manifest.json',manifest);write_csv(ROOT/'测试集图片清单.csv',manifest)
    write_json(ROOT/'feature_cache_manifest.json',cache_manifest)
    write_json(ROOT/'frozen_model.json',first)
    write_json(ROOT/'protection_snapshot.json',protection)
    request = dict(model_directory=str(MODEL),tasks=tasks)
    write_json(ROOT/'identity_replay_request.json',request)
    print('Partition hashes checked; replaying identity matching with frozen cached embeddings',flush=True)
    before = time.perf_counter()
    result = subprocess.run([str(WORKER),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),
                            capture_output=True,text=True,encoding='utf-8',cwd=PROJECT,
                            env=dict(os.environ,PYTHONIOENCODING='utf-8'),check=True)
    (ROOT/'identity_replay_stderr.log').write_text(result.stderr,encoding='utf-8')
    replay = json.loads(result.stdout);write_json(ROOT/'identity_replay_result.json',replay)
    assert len(replay['tasks']) == len(tasks)
    numeric_keys = ('score','margin','reference_similarity')
    max_difference = 0.;export = [];summaries = [];sample_evidence = []
    for task_index,((group,index),task) in enumerate(zip(locations,replay['tasks'])):
        frame = payloads[group]['frames'][index]
        assert task['image'] == tasks[task_index]['image']
        assert task['features_reused'] == bool(tasks[task_index].get('features_input'))
        assert len(frame['records']) == len(task['records'])
        for old,new in zip(frame['records'],task['records']):
            for key in ('id','xyxy','hero_id','hero_name','candidate_name','accepted','agreeing_views'):
                assert old[key] == new[key], f'Replay differs {group}/{frame["name"]}/{key}'
            for key in numeric_keys:
                difference = abs(old[key]-new[key]);max_difference = max(max_difference,difference)
                assert difference <= 1e-6, f'Replay score differs: {group}/{frame["name"]}'
            old.update(new)
            export.append(dict(capture=group,frame=frame['name'],number=old['number'],id=old['id'],
                xyxy=old['xyxy'],hero_name=old['hero_name'],candidate_name=old['candidate_name'],
                accepted=old['accepted'],conservative_accepted=old['accepted'] and old['score']>=.88,
                candidate_display=bool(old['candidate_name']) and old['score']>=.65,
                score=old['score'],margin=old['margin'],reference_similarity=old['reference_similarity'],
                agreeing_views=old['agreeing_views'],detection_confidence=old['detection_confidence'],
                is_ground_truth=False,human_approved=False,crop=str(INPUTS[group]/old['crop'])))
    for group,payload in payloads.items():
        rows = [r for f in payload['frames'] for r in f['records']]
        names = Counter(r['hero_name'] for r in rows if r['accepted'])
        n = len(rows); accepted = sum(names.values())
        s = dict(capture_group=group,capture_label=payload['summary']['capture_label'],images=len(payload['frames']),
                 detections=n,accepted=accepted,unknown=n-accepted,accepted_fraction=accepted/n,
                 conservative_accepted=sum(r['accepted'] and r['score']>=.88 for r in rows),
                 candidate_count=sum(bool(r['candidate_name']) and r['score']>=.65 for r in rows),
                 frames_with_names=sum(any(r['accepted'] for r in f['records']) for f in payload['frames']),
                 predicted_names=dict(names.most_common()),accuracy=None,precision=None,recall=None,
                 ground_truth_available=False,training_performed=False,thresholds_changed=False)
        summaries.append(s)
        sample_evidence.extend(sample_sheet(INPUTS[group],group,payload))
        target = ROOT/'frozen'/group;target.mkdir(parents=True)
        for f in payload['frames']:
            for key in ('preview','original'):
                f[key] = Path(os.path.relpath(INPUTS[group]/f[key],target)).as_posix()
            for r in f['records']:
                r['crop'] = Path(os.path.relpath(INPUTS[group]/r['crop'],target)).as_posix()
        payload['original_run_summary'] = payload['summary'];payload['summary'] = s
        write_json(target/'results.json',payload)
        gallery(ROOT,group,payload)
        page = ROOT/f'{group}.html'
        page.write_text(page.read_text(encoding='utf-8').replace('<option value="baseline">','<option value="baseline" selected>'),encoding='utf-8')
    write_csv(ROOT/'逐框输出.csv',export);write_json(ROOT/'名字输出抽样清单.json',sample_evidence)
    write_csv(ROOT/'名字输出分布.csv',[dict(capture=s['capture_group'],predicted_name=name,occurrences=count,is_ground_truth=False) for s in summaries for name,count in s['predicted_names'].items()])
    for path,digest in protection.items():
        assert sha256(path) == digest, f'Protected input changed during replay: {path}'
    checks.update(identity_records_replayed=len(export),feature_caches_reused=len(cache_manifest),
                  zero_detection_frames=len(tasks)-len(cache_manifest),protected_hashes_unchanged=len(protection))
    verification = dict(passed=True,checks=dict(checks),replay_max_score_difference=max_difference,
                        original_decisions_reproduced=True,model_and_thresholds_unchanged=True,
                        detector_rerun=False,cached_embeddings_reused=True,training_performed=False)
    write_json(ROOT/'verification.json',verification)
    summary = dict(created_local=datetime.now().astimezone().isoformat(),evaluation_kind='observed_fixed_test_set',
                   model_version=MODEL.name,captures=summaries,images=len(manifest),detections=len(export),
                   accepted=sum(s['accepted'] for s in summaries),conservative_accepted=sum(s['conservative_accepted'] for s in summaries),
                   candidate_count=sum(s['candidate_count'] for s in summaries),ground_truth_available=False,
                   training_performed=False,thresholds_changed=False,detector_rerun=False,cached_embeddings_reused=True,
                   replay_and_export_wall_seconds=time.perf_counter()-before,
                   identity_worker_internal_seconds=replay['total_seconds'],total_wall_seconds=time.perf_counter()-started,
                   verified=True,browser_verified=False)
    write_json(ROOT/'summary.json',summary)
    write_json(ROOT/'test_protocol.json',dict(designation='test_observed',captures=[11,12],
        rationale='User designated already-observed captures for fixed evaluation on 2026-11-26',
        new_blind_test=False,independent_games_proven=False,fit_or_calibrate_on_this_set=False,
        input_manifest='test_manifest.json',model_snapshot='frozen_model.json',thresholds=first['configuration']['threshold'],
        detector_outputs_reused=True,identity_features_reused=True,identity_matching_recomputed=True,
        full_human_box_or_identity_truth_available=False,training_eligible=False))
    table = ''.join(f"<tr><td><a href='{s['capture_group']}.html'>{s['capture_label']}</a></td><td>{s['images']}</td><td>{s['detections']}</td><td>{s['accepted']}（{s['accepted_fraction']:.2%}）</td><td>{s['conservative_accepted']}</td><td>{s['unknown']}</td></tr>" for s in summaries)
    detail = '\n'.join(f"| {s['capture_label']} | {s['images']} | {s['detections']} | {s['accepted']}（{s['accepted_fraction']:.2%}） | {s['conservative_accepted']} | {s['unknown']} |" for s in summaries)
    note = ('第11、12次均已看过，从本次起固定登记为测试用途，不称为新盲测。模型、参考库、阈值保持冻结。'
            '复用已校验的检测框及特征缓存，重新执行身份匹配；不是重新跑一遍完整检测和特征提取。'
            '逐框身份结果与历史输出一致。没有完整人工真值，不能计算准确率、精确率或召回率。')
    report = f'''# 第11、12次采集固定测试输出

{note}

| 采集 | 图片 | 检测框 | 原始规则名字 ≥0.85 | 保守规则名字 ≥0.88 | 原始规则 unknown |
|---|---:|---:|---:|---:|---:|
{detail}

合计 {summary['images']} 张、{summary['detections']} 个检测框，原始规则输出 {summary['accepted']} 个名字（{summary['accepted']/summary['detections']:.2%}）。该比例以逐帧检测框为分母，同一棋子可重复计数，不是准确率。原始规则还检查候选差值、不同来源参考支持及三个位置一致性；0.88 是此前已采用的附加筛选。候选展示 ≥0.65 仅供浏览，计数见 summary.json。

数据分区检查：身份 train/calibration/evaluation/protected 的源图 SHA256 交集均为0；实际检测训练和验证图片已逐个检查文件哈希与解码像素哈希，均无重合。未证明来自独立对局，也不能排除所有近重复。历史启发式近重复审计保存在原结果目录，引用记录见 overlap_audit.json。

完整性检查：{checks['source_images_unchanged']} 张原图哈希与副本像素一致；{checks['crops_pixel_and_hash_verified']} 个裁剪逐个检查；{len(cache_manifest)} 个缓存的身份ID和数值完整性通过；{len(export)} 个身份匹配结果复算一致。未训练或调参，未写入真实标签及人工审核记录。

打开 index.html 查看两批逐帧输出，默认显示原始规则；可切换保守规则、候选和 unknown。逐框输出.csv 包含坐标、相似度、候选及最终输出，测试集图片清单.csv 固定源图哈希。图片链接复用本项目既有 artifacts，移动时需保留这些目录：

{INPUTS['capture11']}

{INPUTS['capture12']}
'''
    (ROOT/'测试报告.md').write_text(report,encoding='utf-8')
    samples = ''.join(f"<article><h2>{s['capture_label']}名字抽样</h2><a href='{s['capture_group']}.html'><img style='width:100%' src='{s['capture_group']}_名字输出抽样.jpg' alt='{s['capture_label']}模型名字输出抽样'></a></article>" for s in summaries)
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第11、12次采集测试输出</title><style>{STYLE}</style><header><h1>第11、12次采集测试输出</h1><p>{summary['images']} 张截图 · {summary['detections']} 个检测框 · 冻结模型 {MODEL.name}</p></header><main><p>点击采集名称查看逐帧结果，原图框号与裁剪对应，支持三套规则、名字/unknown 筛选和帧号搜索。</p><table><thead><tr><th>采集</th><th>图片</th><th>检测框</th><th>原始规则名字</th><th>保守规则名字</th><th>原始 unknown</th></tr></thead><tbody>{table}</tbody></table><p>合计名字输出 {summary['accepted']} / {summary['detections']}（{summary['accepted']/summary['detections']:.2%}）。以上是输出覆盖率，所有名字均为模型预测。</p><p>{html.escape(note)}</p><p>核对现有身份分区和检测训练/验证集：未发现相同源图；未证明独立对局。模型仅支持现有28个身份；未通过规则的框输出 unknown。</p><p><a href="测试报告.md">测试报告</a> · <a href="逐框输出.csv">逐框输出 CSV</a> · <a href="名字输出分布.csv">预测名字分布</a> · <a href="测试集图片清单.csv">测试集清单</a> · <a href="test_protocol.json">固定测试协议</a> · <a href="overlap_audit.json">数据交集检查</a> · <a href="verification.json">复算及完整性核验</a></p><div class="evidence">{samples}</div></main></html>'''
    (ROOT/'index.html').write_text(page,encoding='utf-8')
    add_visual_findings()
    launcher = PROJECT/'打开第11和12次测试结果.bat'
    launcher.write_bytes(('@echo off\r\nstart "" "%~dp0artifacts\\captures11_12_test_20261126_v1\\index.html"\r\n').encode('ascii'))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
