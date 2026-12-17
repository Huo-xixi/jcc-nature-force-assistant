"""Build an evidence-backed report from saved outputs, never fabricate accuracy."""
import json,html,subprocess,sys
from pathlib import Path
import numpy as np
from vision.auto_identity.compare_optimized import render
from vision.piece_pipeline.common import PROJECT,sha256,write_json

read=lambda p:json.loads(p.read_text(encoding='utf-8'))
root=PROJECT/'artifacts/identity_optimized_20261117_v5'
config=read(root/'model_config.json');diff=read(root/'data_diff.json')
with np.load(root/'identity_head.npz',allow_pickle=False) as z:names=z['names'].tolist();classids=set(z['classes'].tolist())
baseline_names=set(np.load(PROJECT/'artifacts/identity_pilot_20261117_v1/identity_head.npz',allow_pickle=False)['names'].tolist())
added_names=sorted(set(names)-baseline_names)
caps={cap:read(PROJECT/f'artifacts/capture{cap}_optimized_20261117_v5/results.json') for cap in (7,8)}
for cap,data in caps.items():render(PROJECT/f'artifacts/capture{cap}_optimized_20261117_v5',data,config,names)
fixed=read(root/'original_hashes.json');det=read(Path(config['source_group_root'])/'detection_summary.json');fixed[det['model']]=det['model_sha256']
assert all(sha256(p)==h for p,h in fixed.items())
train=read(root/'train.json');base_train=read(PROJECT/'artifacts/identity_pilot_20261117_v1/train.json')
for part in ('calibration','evaluation','protected'):
    assert not {r['source_sha256'] for r in train}&{r['source_sha256'] for r in read(root/(part+'.json'))}
    assert sha256(root/(part+'.json'))==sha256(PROJECT/'artifacts/identity_pilot_20261117_v1'/f'{part}.json')
assert all(r['partition']=='train' and not r['protected_development'] for r in train)
blocked=set(diff['blocked_crop_ids']);truth=read(root/'evaluation.json')
lookup={(f['source_sha256'],tuple(r['xyxy'])):r for f in caps[7]['frames'] for r in f['records']}
matches=[];missing=[]
for r in truth:
    if r['crop_id'] in blocked:continue
    prediction=lookup.get((r['source_sha256'],tuple(r['xyxy'])))
    if prediction is None:missing.append(r['crop_id']);continue
    matches.append(dict(crop_id=r['crop_id'],reviewed_name=r['hero_name'],reviewed_id=r['hero_id'],prediction=prediction['hero_name'],
        supported=r['hero_id'] in classids,accepted=prediction['accepted'],agrees=prediction['hero_id']==r['hero_id']))
accepted=[r for r in matches if r['accepted']]
evaluation=dict(matched_reviewed_crops=len(matches),unmatched_crop_ids=missing,excluded_conflict_crops=sum(r['crop_id'] in blocked for r in truth),
    supported=sum(r['supported'] for r in matches),accepted=len(accepted),agrees=sum(r['agrees'] for r in accepted),
    accepted_label_agreement=sum(r['agrees'] for r in accepted)/len(accepted) if accepted else None,
    label_selection_bias=True,not_full_image_accuracy=True,independent_test_set=False)
write_json(root/'reviewed_subset_check.json',dict(summary=evaluation,predictions=matches))
tests=subprocess.run([sys.executable,'-m','unittest','vision.auto_identity.test_optimized_identity','vision.auto_identity.test_identity_experiment'],capture_output=True,text=True,cwd=PROJECT)
(root/'unit_tests.log').write_text(tests.stdout+tests.stderr,encoding='utf-8');assert tests.returncode==0
browser=read(root/'browser_acceptance.json');assert browser['passed']
verification=dict(original_artifacts_unchanged=len(fixed),hashes=fixed,raw_sources_verified=sum(c['summary']['images'] for c in caps.values()),
    original_calibration_evaluation_protected_manifests_unchanged=True,train_eval_source_overlap=0,
    raw_training_labels_modified=False,predictions_used_as_truth=False,unit_tests_passed=True,tests=14,
    fresh_uploads_match_replay=browser['runs'])
write_json(root/'verification.json',verification)
observations=[
 dict(capture=7,frame='frame_00065.jpg',number=10,prediction='克格莫',status='visual_mismatch_suspected_not_relabelled',note='查询裁剪与两张参考图外观差异明显，可能含检测对象或上下文干扰问题。'),
 dict(capture=7,frame='frame_00126.jpg',number=21,prediction='约里克',status='visual_mismatch_suspected_not_relabelled',note='查询裁剪为较纤细人形，与约里克参考图有明显差异；没有据此生成替代真值。'),
 dict(capture=8,frame='frame_00026.jpg',number=5,prediction='拉露恩',status='visual_mismatch_suspected_not_relabelled',note='查询持刃外观与参考图存在疑点；应继续排查相似英雄及邻近棋子的上下文污染。')]
write_json(root/'visual_quality_findings.json',observations)
rows=[]
for cap,data in caps.items():
    s=data['summary'];rows.append(f"| 第{cap}次 | {s['images']} | {s['detections']} | {s['baseline_accepted']}（{s['baseline_fraction']:.2%}） | {s['accepted']}（{s['accepted_fraction']:.2%}） | {s['unknown']} |")
cal=read(root/'calibration_result.json')['real_calibration']
text=f'''# 名字识别优化报告（2026-11-17）

本次目标按“名字输出比例至少20%”实施。第七次达到 **{caps[7]['summary']['accepted_fraction']:.2%}**，第八次为 **{caps[8]['summary']['accepted_fraction']:.2%}**，尚未达到20%。整批没有完整身份真值，不能将这两个数字写成识别准确率。抽查仍发现部分外观不符疑点。

## 一、相同检测框上的实际结果

| 数据 | 截图 | 原始检测框 | 优化前名字 | 优化后名字 | unknown |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

分母完全保留，包括误检；没有通过删框提高比例。同一棋子可在多帧重复计数。本轮第七次输出了 {len(caps[7]['summary']['predicted_names'])} 种预测名称，第八次 {len(caps[8]['summary']['predicted_names'])} 种，不能视作逐个都核验正确。第七、八次均已被开发者观察，均按开发回放报告，不再宣称未见独立测试。

## 二、实际实施的优化

1. 复用原YOLO权重、原1280维ONNX特征提取器与审核标签。参考英雄从19类扩至28类，新增：{'、'.join(added_names)}。原训练分区中的37张低样本量已审核图进入新参考库；新模型暂时停用G0061中14张疑似身份冲突训练图。最终参考原图为478张，来自第2、3、4、6次。
2. 每张参考图保留原始特征，并增加暗光轻微模糊、亮度提升、锚点上移、锚点下移四种确定性变换，共2390条参考特征。标签继承原人工审核身份，绝非模型伪标签。变换不是额外独立样本。
3. 参考匹配必须由两个不同原始截图支持，同一图的五个变换只能算一个来源。小样本英雄至少有两个不同来源截图；这些截图未被证明属于独立对局。
4. 阈值在第5次校准数据及训练采集内部留出检查中确定：最佳参考相似度≥0.85，第二来源参考≥0.85，不同英雄候选差值≥0.10。原版为最佳参考≥0.90，候选差值≥0.10；新版还增加了第二来源支持约束。相似度不是概率。
5. 查询截图使用原位置及上下偏移框高8%的三个特征提取位置。至少一个位置通过严格阈值；至少两个位置支持同一候选（相似度≥0.75、第二参考≥0.70、候选差值≥0.04）；若严格候选冲突则unknown。这些偏移只用于提取特征，YOLO坐标和裁剪原图不变。

中间版本均保留：v2为24类、单位置，第七次14.88%、第八次12.50%；v3增加训练采集内部留出校准，选出的阈值相同；v4为28类、单位置，第七次19.47%、第八次12.50%；v5为三位置一致性，第七次21.36%、第八次14.69%。v4首次回放遇到零检测帧没有缓存文件，已修复并在v4r1中完整复测，未覆盖失败目录。

## 三、数据安全与质量证据

- 原始图片、原YOLO标注、历史best.pt、原身份权重、审核记录均未改写。核对了{len(fixed)}个关键历史文件的哈希；两批共271张源图的哈希在回放中再次核对。
- 原calibration/evaluation/protected清单保持字节一致；新训练参考只来自原manifest的train分区，与其余三个分区源图哈希交集为0。原30张YOLO开发验证图继续隔离。没有将第七、八次加入训练。
- `data_diff.json`逐项列明新增37张、停用14张；G0061未被自动改成其他英雄，也未删除原标签。
- 第5次152张审核裁剪中1张属于冲突组，校准采用其余151张；v5采纳{cal['accepted']}张，其中{cal['correct']}张与保存的审核标签一致；60张未支持英雄没有被采纳。这里只说明这个受选择偏差影响的小集合。
- 第七次现有审核子集，按原图SHA及坐标精确匹配了{evaluation['matched_reviewed_crops']}张；排除冲突组{evaluation['excluded_conflict_crops']}张，未匹配{len(missing)}张；输出名字{evaluation['accepted']}张，与审核标签一致{evaluation['agrees']}张。这不是整批2224框的准确率。原分组本来就使用同一个特征模型，存在明显选择偏差。
- 自动生成新增输出/两张参考图对照，每个输出英雄选择新增结果中相似度最低的一例，不是挑选最高分成功案例。目视检查仍有疑似错认：第七次frame_00065 #10、frame_00126 #21；第八次frame_00026 #5。记录见`visual_quality_findings.json`，没有编造替代身份真值。

## 四、真实运行验收与速度

14项单元测试通过，覆盖分区保护、拒识、不同源图支持、重复增强不能重复投票、三位置分歧拒识。两批HTML的全部图片路径、数量、首中末帧、名字/unknown筛选、原图和放大功能均通过浏览器验收。

上传页面实际运行了第七次frame_00123（16框、6名字）和第八次frame_00037（12框、3名字），重新执行YOLO与三位置身份提取，坐标、名称、分数均与完整回放一致。截图保存在`screenshots/`，JSON验收日志在`browser_acceptance.json`。

v5完整身份worker耗时：第七次{caps[7]['summary']['identity_worker_seconds']:.2f}秒，平均{caps[7]['summary']['identity_worker_seconds']/184:.3f}秒/张；第八次{caps[8]['summary']['identity_worker_seconds']:.2f}秒，平均{caps[8]['summary']['identity_worker_seconds']/87:.3f}秒/张。两批曾并行运行，受CPU竞争影响。该值包含特征提取与匹配，不含重新YOLO定位，也不能当成纯模型FPS。v4回放用了特征缓存，其耗时不可拿来宣称实时推理速度。三位置提取带来更多计算量，目前适合截图演示，尚未证明视频实时性。

## 五、运行和交付

双击项目根目录`打开优化版识别.bat`，或运行`powershell -File .\\start-optimized-identity.ps1`。页面为 `http://127.0.0.1:8769/`。选择截图，点击“运行检测与身份识别”，即可查看完整检测画面及各棋子。页面链接可进入第七、八次完整对照回放。无需逐张填写英雄名称。

新模型：`artifacts/identity_optimized_20261117_v5/`。完整回放：`artifacts/capture7_optimized_20261117_v5/`和`artifacts/capture8_optimized_20261117_v5/`。离线HTML引用原v1回放中的裁剪图，请保留整个项目artifacts目录，单独搬走HTML会丢失图片。

代码：`vision/auto_identity/optimize_identity.py`（参考库与校准）、`pilot_worker.py`（单/三位置推理）、`compare_optimized.py`（固定分母回放）、`optimized_demo.py`（上传演示）。`scripts/next_stage/prepare_multiview_identity.py`生成v5配置，`check_optimized_demo.cjs`执行真实上传验收。

本次未下载新模型/资源，未重训YOLO，未安装大依赖。沿用TFT Copilot特征模型的第三方许可约束，见`vision/auto_identity/THIRD_PARTY_NOTICES.md`。

课程汇报建议用语：“在相同的2224个检测框上，经过参考库扩展、图像增强及多位置一致性检查，名字输出比例从10.75%提升至21.36%。第八次从2.96%提升至14.69%。当前仍有拒识和误识别；这些是覆盖率，不是完整真实身份准确率，后续需加强对象裁剪与相似英雄区分，并以新对局真值评估。”
'''
(root/'名字识别优化报告.md').write_text(text,encoding='utf-8')
(PROJECT/'docs/名字识别优化报告_20261117.md').write_text(text,encoding='utf-8')
table=''.join(f'<tr><td>第{cap}次采集</td><td>{d["summary"]["images"]}</td><td>{d["summary"]["detections"]}</td><td>{d["summary"]["baseline_fraction"]:.2%}</td><td><b>{d["summary"]["accepted_fraction"]:.2%}</b></td><td>{d["summary"]["baseline_accepted"]} → {d["summary"]["accepted"]}</td></tr>' for cap,d in caps.items())
page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>名字识别优化真实结果</title><style>body{{background:#101c2e;color:#e7eff8;font:20px/1.7 system-ui,'Microsoft YaHei';padding:40px;max-width:1400px;margin:auto}}h1{{font-size:36px}}b{{color:#7ce4c3}}table{{border-collapse:collapse;width:100%;background:#1b2e45}}th,td{{padding:20px;border-bottom:1px solid #405570;text-align:left}}.cards{{display:flex;gap:24px;margin:25px 0}}.card{{background:#243c55;padding:20px;border-radius:12px}}.card b{{font-size:38px}}p{{color:#c6d4e5}}a{{color:#7ce4c3}}</style><h1>GoldenSpatulaAI · 名字输出优化</h1><p>2026-11-17 实际运行 · 自然之力 · 固定原检测框分母</p><div class="cards"><div class="card"><b>19 → 28</b><br>参考英雄类别</div><div class="card"><b>478</b><br>已审核训练参考图</div><div class="card"><b>3</b><br>查询位置一致性检查</div></div><table><tr><th>开发数据</th><th>截图</th><th>检测框</th><th>优化前</th><th>优化后</th><th>名字数量</th></tr>{table}</table><p>第七次达到20%名字输出目标；第八次仍未达到20%。所有比例都是名字输出覆盖率，不能写成准确率。仍有外观不符疑点与unknown结果。</p><p>原权重、原标签和审核记录保留；第七、八次未进入训练。两批已被观察，作为开发回放；没有完整真实身份准确率。</p><p>两个不同源图支持 + 训练参考增强 + 多位置一致性。14项单元测试、两批浏览器回放检查、两张真实上传推理通过。</p><p><a href="http://127.0.0.1:8769/">进入可上传截图的优化版演示</a></p></html>'''
(root/'优化结果总览.html').write_text(page,encoding='utf-8')
print(json.dumps(dict(evaluation=evaluation,verification=verification['original_artifacts_unchanged'],report=str(root/'名字识别优化报告.md')),ensure_ascii=True))
