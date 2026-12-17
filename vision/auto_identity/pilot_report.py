"""Render actual audit/experiment outputs into a portable report and contact sheet."""
import argparse
import base64
import html
import json
import math
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
from .catalog import read
from vision.piece_pipeline.common import write_json,sha256


def build(out):
    audit=read(out/'audit_summary.json');stats=read(out/'class_statistics.json')
    config=read(out/'model_config.json');metrics=read(out/'evaluation_metrics.json')
    verification=read(out/'verification.json');log=read(out/'training_log.json')
    root=Path(config['source_group_root']);pred=read(out/'evaluation_predictions.json')
    selected=metrics['models'][config['selected_model']]
    counts=audit['partition_counts'];insufficient=len(read(out/'insufficient_training.json'))
    known_classes=sum(r['supported'] for r in metrics['per_class'])
    unknown_classes=len(metrics['per_class'])-known_classes
    coverage=100*selected['coverage'];unknown=selected['total']-selected['accepted']
    model_title={'nearest_reference':'参考图特征匹配','linear_head':'线性分类头'}[config['selected_model']]
    supported=[r['name'] for r in stats if r['eligible']]
    unsupported=[r['name'] for r in stats if not r['eligible']]
    write_json(out/'dataset_config.json',dict(schema_version=1,game='金铲铲之战',season='自然之力',
        crop_root=str(root),source_paths='absolute per-record source_path',
        splits={s:str((out/(s+'.json')).resolve()) for s in ['train','calibration','evaluation','protected','quarantine']},
        insufficient_training=str((out/'insufficient_training.json').resolve()),
        identities_supported_by_pilot=supported,identity_origin='human_group_review',
        localization_origin='yolo_prediction',independent_test_set=False,
        raw_data_modified=False,review_revision=config['review_revision']))
    rows=[]
    for s in stats:
        c=s['by_partition'];fit=c.get('train',0) if s['eligible'] else 0
        rows.append(f"| {s['name']} | {s['total']} | {fit} | {c.get('calibration',0)} | {c.get('evaluation',0)} | {c.get('protected',0)} | {c.get('quarantine',0)} | {'参与' if s['eligible'] else '样本不足'} |")
    full=[]
    for run in verification['full_screenshot_runs']:
        d=Path(run['directory']);det=read(d/'detections.json');timing=read(d/'timing.json')
        full.append(dict(source=Path(det['source_image']).name,**run,time=timing['total_seconds'],identity_seconds=timing['identity']))
    report=f'''# 数据检查、安全划分与身份识别小规模实验

完成日期：2026-11-17；审核快照版本：{audit['review_revision']}；赛季：自然之力（用户确认）。

## 本次结果

已核验 {audit['approved_crops']} 张用户确认裁剪图，涉及 {audit['heroes']} 个英雄 ID；{audit['raw_images_verified']} 张原始截图哈希一致。用户排除的塔里克原第 41 张和费德提克原第 10 张不在输入中。

首轮训练使用 {audit['fit_crops']} 张、{audit['eligible_heroes']} 个英雄。已运行参考图特征匹配和一个 250 步线性分类头；依据校准集的正确接受数及错误接受惩罚选择{model_title}作为试验推理方案，同分按预设次序选择。线性头的训练权重也已保存。冻结现有 1280 维视觉特征，无下载，无全网络训练，无历史模型覆盖。

## 安全划分

| 用途 | 采集来源 | 实际使用张数 |
|---|---|---:|
| 训练 | 第二、三、四、六次 | {audit['fit_crops']} |
| 阈值校准与模型选择 | 第五次 | {counts.get('calibration',0)} |
| 保留开发评估 | 第七次 | {counts.get('evaluation',0)} |
| 原开发数据保护 | 第一次 | {counts.get('protected',0)} |
| 重复或跨划分相似隔离 | 各批 | {counts.get('quarantine',0)} |
| 训练分区内但英雄样本不足 | 第二、三、四、六次 | {insufficient} |

总计 {audit['approved_crops']} 张。训练分区原有 {counts.get('train',0)} 张，其中 {insufficient} 张所属英雄未满足至少 8 张训练图、4 个源截图的首轮门槛。数据划分采用 JSON 清单引用原文件，无移动、删除或标签改写；dataset_config.json 可定位全部文件。

原来的 {audit['historical_dev_images']} 张开发验证原图继续隔离。训练、校准、评估及保护分区的源截图 ID 和裁剪哈希无交叉。同一采集批次完整分配到同一用途，未随机打散相邻视频帧。发现 {audit['crop_duplicate_components']} 个近重复裁剪组件及 {audit['source_cross_partition_links']} 对跨用途相似原截图；跨用途组件的非保护成员保守隔离，同用途同身份组件只保留一个代表。冲突检查依据见 duplicate_audit.json。

近重复检测采用 pHash 距离不超过 4，并结合缩略图 RGB 平均差及宽高比；这是启发式检查，不能证明所有相邻画面都被排除。{counts.get('quarantine',0)} 张隔离图仍保留原文件和身份审核记录，不表示全部是坏图。

## 实际识别结果与限制

模型及拒识阈值仅在第五次采集的 {counts.get('calibration',0)} 张图上选择，然后冻结，再评估第七次。所选模型分数阈值 ≥{config['threshold']['score']:.2f}，第一与第二候选英雄差值 ≥{config['threshold']['margin']:.2f}，参考相似度 ≥{config['threshold']['support']:.2f}；分数语义为 {config['score_semantics']}，不是正确概率。

第七次开发评估共 {selected['total']} 张，涉及 {len(metrics['per_class'])} 个英雄。其中 {known_classes} 个英雄属于本轮支持名单，{selected['supported']} 张中有 {selected['closed_set_correct']} 张第一候选与审核身份一致；其余 {unknown_classes} 个英雄共 {selected['unsupported']} 张不属于本轮支持名单，其中 {selected['unsupported_rejected']} 张返回 unknown。最终输出名字 {selected['accepted']} 张，其中 {selected['correct_accepted']} 张正确，覆盖率为 {coverage:.2f}%。两种模型的完整对比见 evaluation_metrics.json，逐图预测及全部分数见 evaluation_predictions.json。

**这些结果不能作为全场景识别准确率。** 样本来自已经按同一视觉特征筛选过的相似组，有选择偏差；采集文件夹也没有证据证明分别来自独立对局。{len(supported)} 个支持英雄中只有 {known_classes} 个出现在本轮保留评估中，其余 {len(supported)-known_classes} 个缺少该批次验证。未分层验证全部星级、装备、皮肤、角度与遮挡，也没有面向所有未知英雄的拒识保证。第一次采集未用于本轮模型训练、阈值选择或成绩汇报。

## 完整截图运行

实际重新运行了 3 张第七次采集原截图的 YOLO 检测、裁剪、现场视觉特征提取及身份预测。选择规则为审核图数最多的三张原图，同数按文件名排序，未依据全图预测效果挑图。

| 原图 | 检测框 | 输出名字 | unknown | 全流程耗时（秒，含启动） |
|---|---:|---:|---:|---:|
'''
    report+='\n'.join(f"| {r['source']} | {r['detections']} | {r['accepted']} | {r['detections']-r['accepted']} | {r['time']:.2f} |" for r in full)
    total_detections=sum(r['detections'] for r in full);total_accepted=sum(r['accepted'] for r in full)
    identity_times=[r['identity_seconds'] for r in full]
    report+=f'''

{len(full)} 张合计 {total_detections} 个检测框、{total_accepted} 个输出名字、{total_detections-total_accepted} 个 unknown。这些全图检测框没有完整人工身份真值，因此不计算全图准确率。图上的识别分数是模型分数，不是“正确率”。身份模块 CPU 含模型加载 {min(identity_times):.2f}～{max(identity_times):.2f} 秒/图；本次没有实现持续视频实时推理。

## 每个英雄的数据情况

| 英雄 | 审核总数 | 实际训练 | 校准 | 评估 | 保护 | 隔离 | 首轮状态 |
|---|---:|---:|---:|---:|---:|---:|---|
'''
    report+='\n'.join(rows)
    report+=f'''

支持名单：{'、'.join(supported)}。

暂不支持：{'、'.join(unsupported)}。这些英雄的样本没有被丢弃；其校准/评估图片可用于检查 unknown，训练来源不足的样本见 insufficient_training.json。自动预测不回写为真实标签。

## 验证与下一步

{verification['unit_tests_passed']} 项单元测试通过；现场重算 {verification['fresh_feature_rows']} 个已审核位置的特征，与原缓存最大绝对误差为 {verification['fresh_feature_max_abs_error']}，预测结果一致。原始图片、裁剪图、审核记录、历史数据/标签、模型等共核验 {verification['original_files_verified']} 个文件，修改数为 0；另核验 {verification['feature_cache_files_verified']} 个特征缓存。实际预测截图在 full_screenshot_runs，日志在 verification 和 training_log.json。

下一步优先补充未支持英雄在训练来源中的独立画面，并采集新的完整对局验证。优先考虑卡尔玛、瑟提、乐芙兰、阿狸等当前截图中常见但本轮缺少训练来源的英雄。无需重新逐张标注已有审核图片；可继续自动分组后批量审核。当前首轮模型没有替换 8767 网页的旧身份模块，避免把有限样本的开发成绩当作已完成的上线验证。

视觉特征来自现有 TFT Copilot 模型，仅复用冻结特征；遵循项目 THIRD_PARTY_NOTICES.md 中的 PolyForm Noncommercial 1.0.0 声明。
'''
    (out/'数据检查与身份识别实验报告.md').write_text(report,encoding='utf-8')
    code=Path(__file__).parent
    write_json(out/'implementation_hashes.json',{str(p):sha256(p) for p in [code/n for n in
        ['identity_experiment.py','pilot_worker.py','pilot_predict.py','verify_pilot.py','pilot_report.py','test_identity_experiment.py']]})
    command=f'''# 运行说明

本目录为一次固定划分实验，禁止在同一目录重复训练覆盖。所有结果均引用本地原始图片，未修改原数据。

## 查看结果

双击“实验结果.html”可离线查看数据统计、{len(supported)} 个支持英雄、全部 {selected['total']} 个开发评估裁剪图，以及三张真实截图结果。无需启动服务器。

## 对一张自然之力截图运行试验模型

```powershell
Set-Location -LiteralPath '{code.parents[1]}'
& 'D:\\Anaconda\\envs\\pedestrian-tracking\\python.exe' -m vision.auto_identity.pilot_predict '你的截图完整路径.jpg' --model-directory '{out.resolve()}' --output '{(out/'manual_runs').resolve()}'
```

自动复用现有 YOLO 权重与 ONNX 环境。每次运行生成独立目录，包含 identity_preview.jpg、identities.json、detections.json、crops 和 timing.json。用户需要提供的只有截图。当前支持 {len(supported)} 个英雄，对证据不足的检测返回 unknown。若把其他赛季截图输入本实验，结果不具备适用性，程序尚无可靠自动赛季判定。

## 重新建立一次实验

在项目目录用同一 Python 依次运行（将输出改成未存在的新目录）：

```powershell
python -m vision.auto_identity.identity_experiment audit --output artifacts/identity_pilot_new
python -m vision.auto_identity.identity_experiment train --output artifacts/identity_pilot_new
python -m vision.auto_identity.verify_pilot --output artifacts/identity_pilot_new
python -m vision.auto_identity.pilot_report --output artifacts/identity_pilot_new
```

`python` 必须指向上述现有 pedestrian-tracking 环境。不要根据保留评估结果反复调整阈值后仍将它称作未见数据。新实验需明确新的开发/独立测试方案。

关键文件：dataset_config.json（数据入口）、manifest.json（全量逐图去向）、class_statistics.json（类别统计）、duplicate_audit.json（近重复依据）、model_config.json（模型阈值及来源）、identity_head.npz（新训练头和训练参考向量）、evaluation_metrics.json（有范围限定的真实开发结果）。
'''
    (out/'运行说明.md').write_text(command,encoding='utf-8')
    # Self-contained report: local media bytes are embedded for offline browsing.
    def img(path):
        p=Path(path);mime='image/png' if p.suffix=='.png' else 'image/jpeg'
        return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
    cards=[]
    for r in pred:
        cards.append('<article data-state="'+('accepted' if r['accepted'] else 'unknown')+'" data-name="'+html.escape(r['true_name'])+'"><img loading="lazy" src="'+img(root/r['crop'])+'"><b>审核：'+html.escape(r['true_name'])+'</b><span>预测：'+html.escape(r['hero_name'])+'</span><small>分数 '+f"{r['score']:.3f}"+' · '+html.escape(r['crop_id'])+'</small></article>')
    galleries=''.join('<figure><figcaption>'+html.escape(r['source'])+f" · {r['accepted']} 个名字 / {r['detections']} 个检测框"+'</figcaption><img src="'+img(Path(r['directory'])/'identity_preview.jpg')+'"></figure>' for r in full)
    table=''.join('<tr><td>'+html.escape(s['name'])+'</td><td>'+str(s['total'])+'</td><td>'+str(s['by_partition'].get('train',0) if s['eligible'] else 0)+'</td><td>'+str(s['by_partition'].get('evaluation',0))+'</td><td>'+('支持' if s['eligible'] else '样本不足')+'</td></tr>' for s in stats)
    document='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GoldenSpatulaAI 身份识别首轮实验</title><style>
body{margin:0;background:#0e1927;color:#e8eef7;font:16px/1.7 system-ui,'Microsoft YaHei'}main{max-width:1250px;margin:auto;padding:32px}h1{font-size:30px}h2{margin-top:38px}.notice{background:#473816;border:1px solid #ab8740;padding:18px;border-radius:12px}.stats{display:flex;gap:16px;flex-wrap:wrap}.stats p{background:#20324b;padding:18px;border-radius:10px;min-width:150px}.stats strong{display:block;font-size:30px;color:#7be7c6}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}article{padding:12px;background:#20324b;border-radius:10px;display:flex;flex-direction:column}article img{height:140px;object-fit:contain}small{font-size:11px;overflow-wrap:anywhere;color:#aebfd6}figure{margin:18px 0}figure img{width:100%;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #33465d;text-align:left}input,select{font:inherit;padding:8px;margin:8px 8px 16px 0}a{color:#8ce6cd}[hidden]{display:none!important}
</style>'''+f'''<main><h1>GoldenSpatulaAI · 身份识别首轮实验</h1><p>自然之力 · 审核版本 {audit['review_revision']} · 原始数据和历史权重未改动</p>
<div class="stats"><p><strong>{audit['approved_crops']:,}</strong>已审核裁剪图</p><p><strong>{audit['fit_crops']} / {len(supported)}</strong>训练图片 / 支持英雄</p><p><strong>{counts.get('calibration',0)} / {selected['total']}</strong>校准 / 保留开发评估</p><p><strong>{counts.get('protected',0)}</strong>第一次采集保护图</p></div>
<div class="notice"><b>这是有选择偏差的小规模开发实验。</b>保留样本中，{known_classes} 个已支持英雄的 {selected['supported']} 张中，第一候选与审核标签一致 {selected['closed_set_correct']} 张；未支持英雄有 {selected['unsupported_rejected']} 张返回 unknown。输出名字覆盖率 {coverage:.2f}%。不能据此声称任意截图识别准确率，也不构成独立对局测试。</div>
<h2>数据划分</h2><p>训练：第二、三、四、六次；校准：第五次；保留评估：第七次；第一次继续隔离。{counts.get('quarantine',0)} 张近重复或跨分区相似样本隔离，另有 {insufficient} 张训练来源样本因类别不足未参与拟合。</p>
<h2>真实完整截图运行</h2><p>重新运行 YOLO 和身份模块，{len(full)} 张共 {total_detections} 个检测框，{total_accepted} 个输出名字，{total_detections-total_accepted} 个 unknown。全图没有完整身份真值，不能计算准确率。图中分数不是正确概率。</p>'''+galleries+f'''
<h2>逐图开发评估（{selected['total']} 张）</h2><p>“审核”来自已保存的人类身份标签；“预测”是本次模型输出。</p><input id="search" placeholder="筛选审核英雄名称"><select id="filter"><option value="all">全部结果</option><option value="accepted">输出名字</option><option value="unknown">unknown</option></select><div class="grid">'''+''.join(cards)+f'''</div><h2>{len(stats)} 个英雄的数据情况</h2><table><thead><tr><th>英雄</th><th>审核总数</th><th>实际训练</th><th>保留评估</th><th>首轮状态</th></tr></thead><tbody>'''+table+f'''</tbody></table><p>{verification['unit_tests_passed']} 项测试通过；{verification['original_files_verified']:,} 个受保护文件核验未改动；{verification['fresh_feature_rows']} 个现场提取特征与缓存一致。详细依据见同目录报告与 JSON 清单。</p></main>'''+'''<script>
const search=document.querySelector('#search'),filter=document.querySelector('#filter');function update(){for(const card of document.querySelectorAll('article'))card.hidden=!(card.dataset.name.includes(search.value.trim())&&(filter.value==='all'||card.dataset.state===filter.value));}search.addEventListener('input',update);filter.addEventListener('change',update);
</script></html>'''
    (out/'实验结果.html').write_text(document,encoding='utf-8')
    # An actual-output contact sheet, with one sample of each represented hero.
    chosen=[];seen=set()
    for r in pred:
        if r['true_id'] not in seen:chosen.append(r);seen.add(r['true_id'])
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    sheet=Image.new('RGB',(1200,100+math.ceil(len(chosen)/6)*220),'#102033');draw=ImageDraw.Draw(sheet)
    draw.text((20,12),'真实开发评估样例：人审身份 → 本轮预测（分数不是正确概率）',font=font,fill='white')
    draw.text((20,44),f"{selected['total']} 张中输出名字 {selected['accepted']} 张，unknown {unknown} 张；样本经过相似度筛选，有选择偏差。",font=font,fill='#ffd577')
    for i,r in enumerate(chosen):
        x=(i%6)*200;y=100+(i//6)*220
        with Image.open(root/r['crop']) as im:tile=ImageOps.contain(im.convert('RGB'),(180,145))
        sheet.paste(tile,(x+(200-tile.width)//2,y))
        draw.text((x+8,y+150),'审核：'+r['true_name'],font=font,fill='white')
        draw.text((x+8,y+179),'预测：'+r['hero_name'],font=font,fill='#7be7c6' if r['accepted'] else '#ffd577')
    sheet.save(out/'真实评估裁剪示例.jpg',quality=94)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output)
