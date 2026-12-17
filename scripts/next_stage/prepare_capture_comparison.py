"""Prepare a truthful course-report comparison from completed frozen-model runs."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

PROJECT=Path(__file__).resolve().parents[2]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
out=PROJECT/'artifacts/capture7_test_20261117_v1'
other=PROJECT/'artifacts/capture8_test_20261117_v1'
a=read(out/'results.json')['summary'];b=read(other/'results.json')['summary']
fixed_a=read(out/'frozen_model.json');fixed_b=read(other/'frozen_model.json')
assert fixed_a['hashes']==fixed_b['hashes'],'Comparison requires the exact same model and data configuration'
assert fixed_a['configuration']['threshold']==fixed_b['configuration']['threshold']
report=f'''# 第七、八次采集对比与汇报口径

## 结论

两批均使用同一 YOLO 权重、同一 19 英雄身份模型、同一阈值。对比中没有训练或调参。

| 项目 | 第七次：完整开发场景 | 第八次：新采集场景 |
|---|---:|---:|
| 截图数 | {a['images']} | {b['images']} |
| 检测框数 | {a['detections']} | {b['detections']} |
| 输出名字 | {a['accepted']} | {b['accepted']} |
| unknown | {a['unknown']} | {b['unknown']} |
| 名字输出比例 | {a['accepted_fraction']:.2%} | {b['accepted_fraction']:.2%} |
| 有名字输出的截图 | {a['frames_with_names']} | {b['frames_with_names']} |

**以上是输出覆盖程度，不是准确率。** 两批都缺少全图完整身份真值，不能计算或比较整体识别准确率。同一棋子会在连续帧重复出现，检测框总数不等于不同棋子数。

第七次此前已作为保留开发评估来源，不能因其演示效果较好而改称全新独立测试集。它与当前训练源截图哈希重合 {a['split_overlap_images']['train']} 张、校准源截图重合 {a['split_overlap_images']['calibration']} 张；仍缺少对局独立性的完整证明。它与前期采集库存中的重复是预期情况。

此前 208 张已审核裁剪图的评估是筛选子集：输出名字 70 张，均与已保存审核标签一致，138 张 unknown。这不等于完整第七次或任意截图准确率为 100%；分组使用过相同视觉特征，存在选择偏差，且第八次测试提示 G0061 可能有身份标签混淆，标签一致性也不能替代真实身份核查。

## 建议的演示顺序

1. 展示已完成流程：原始截图 → YOLO 定位 → 自动裁剪 → 身份匹配 → 名称或 unknown。
2. 打开第七次测试页面，演示一张真实截图。第 123 帧此前包含已审核位置，可作为流程示例；这是明确选择的演示样例，不代表全部截图表现。
3. 展示上表，说明新场景名字输出减少；展示第八次战斗画面中的遮挡与界面误检实例。
4. 说明下一步：复核 G0061 的塔里克/约里克身份疑点、过滤界面误检、补充不同姿态及背景的数据、建立新的独立对局评估。

模型只支持 19 个英雄，未覆盖名单的英雄通常应返回 unknown。不要把低置信度候选当作已识别英雄，也不要只降低阈值来美化成绩。

## 汇报时可以直接说

“本阶段已打通棋子检测、裁剪和身份识别的完整流程。基于人工批量审核的数据，建立了支持 19 个英雄的首轮身份识别模型，并实现证据不足时返回 unknown。

在不改变模型和阈值的条件下，我们测试了第七次的 {a['images']} 张截图和第八次的 {b['images']} 张截图，名字输出比例分别为 {a['accepted_fraction']:.2%} 和 {b['accepted_fraction']:.2%}。这里统计的是输出覆盖程度，不是识别准确率。

第七次属于保留开发评估场景；第八次的新背景和战斗场景暴露出当前泛化不足，同时发现了界面误检和身份标签混淆疑点。下一阶段将优先提高标签质量和场景覆盖，再使用独立对局验证。”

## 文件

- 第七次全部截图页面：第七次采集测试.html。
- 第八次全部截图页面：相邻 capture8_test_20261117_v1 目录中的第八次采集测试.html。
- 汇报配图：汇报对比.png（根据实际 JSON 结果生成）。
- 逐图预测与验收：两目录的 results.json、verification.json、browser_acceptance.json。
'''
(out/'汇报对比与讲稿.md').write_text(report,encoding='utf-8')
canvas=Image.new('RGB',(1440,940),'#101c2c');draw=ImageDraw.Draw(canvas)
large=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',38)
medium=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',26)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
draw.text((45,28),'棋子身份识别：开发场景与新采集场景',font=large,fill='white')
draw.text((45,92),'同一模型 · 19 个支持英雄 · 相同拒识阈值 · 全部截图均参与',font=small,fill='#a9bed9')
for i,(s,title) in enumerate([(a,'第七次：完整开发场景'),(b,'第八次：新采集场景')]):
 x=45+i*690;draw.rounded_rectangle((x,150,x+650,650),radius=18,fill='#20334b')
 draw.text((x+25,175),title,font=medium,fill='#86eccb')
 for j,line in enumerate([f"截图：{s['images']} 张",f"检测框：{s['detections']} 个",f"名字输出：{s['accepted']} 个",f"unknown：{s['unknown']} 个"]):
  draw.text((x+25,245+j*54),line,font=medium,fill='white')
 draw.text((x+25,478),f"名字输出比例：{s['accepted_fraction']:.2%}",font=medium,fill='#ffda91')
 draw.rounded_rectangle((x+25,540,x+620,570),radius=10,fill='#42566d')
 width=max(2,int(595*s['accepted_fraction']));draw.rectangle((x+25,540,x+25+width,570),fill='#65d8b1')
 draw.text((x+25,596),'按检测框次数统计，含连续帧重复棋子',font=small,fill='#b7c7da')
draw.text((45,697),'名字输出比例 ≠ 识别准确率；缺少完整真值，未计算整体准确率。',font=medium,fill='#ffda91')
draw.text((45,760),'第七次用于开发评估与流程演示，不能改称全新独立测试集。',font=small,fill='white')
draw.text((45,808),'目前问题：跨场景识别不足、界面误检、疑似身份标签混淆。',font=small,fill='white')
draw.text((45,856),'下一步：复核标签、补充姿态与背景覆盖、使用独立对局验证。',font=small,fill='white')
canvas.save(out/'汇报对比.png')
print(json.dumps(dict(capture7=a,capture8=b),ensure_ascii=True))
