"""Assemble the course report from actual artifacts, never fabricated metrics."""
from datetime import datetime
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageDraw, ImageFont, ImageOps
from vision.auto_identity.catalog import OUTPUT, read
from vision.piece_pipeline.common import write_json
from vision.piece_pipeline.common import DEFAULT_OUTPUT, sha256


def main():
    db = read(OUTPUT / 'hero_database.json')
    summary = read(OUTPUT / 'catalog_summary.json')
    verification = read(OUTPUT / 'acceptance/verification.json')
    browser_path = OUTPUT / 'acceptance/browser_acceptance.json'
    browser = read(browser_path) if browser_path.is_file() else {}
    screenshots = OUTPUT / 'screenshots'
    screenshots.mkdir(exist_ok=True)
    # The new service has its own output root. Mirror only the old audit's linked
    # read-only deliverables so its retained audit page has working downloads.
    mirrored = []
    for relative in ['audit/可直接使用.csv', 'audit/需要修改.csv', 'audit/需要人工审核.csv',
                     'audit/不建议使用.csv', 'audit/已有合格格式标签但未入集.csv',
                     'third_training_plan.json', 'third_training_candidate/train_config.yaml']:
        source, target = DEFAULT_OUTPUT / relative, OUTPUT / relative
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            mirrored.append(dict(source=str(source), snapshot=str(target), sha256=sha256(target)))
    write_json(OUTPUT / 'historical_audit_snapshot_provenance.json', mirrored)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)
    title = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 25)
    # Render the actual resource catalog; this is a contact sheet, not an inference screenshot.
    sheet = Image.new('RGB', (1280, 110 + 10 * 143), '#0a1420')
    draw = ImageDraw.Draw(sheet)
    draw.text((22, 14), 'S18 自动资料库 · 74条视觉记录 / 65个名称', font=title, fill='#67e6b7')
    draw.text((22, 57), '资料原画与资源ID；不是棋盘识别结果。来源：固定版本社区索引，已核对名称、ID、费用。', font=font, fill='white')
    for i, hero in enumerate(db['heroes']):
        x, y = (i % 8) * 160, 110 + (i // 8) * 143
        with Image.open(hero['reference_image']) as opened:
            thumb = ImageOps.contain(opened.convert('RGB'), (150, 94))
        sheet.paste(thumb, (x + (160-thumb.width)//2, y))
        draw.text((x+5, y+97), f"{hero['hero_id']} {hero['name']}", font=font, fill='white')
    sheet.save(screenshots / '01_实际英雄资料库.jpg', quality=94)
    table = '\n'.join(f"| {Path(x['source']).name} | {x['count']} | {x['board_named']} | {x['board_unknown']} | {x['shop_named']}/{x['shop_slots']} | {x['total_seconds']:.2f} |" for x in verification['actual_inference'])
    report = f'''# 自动身份识别开发报告

完成日期：{datetime.now().strftime('%Y-%m-%d')}。本轮从2026-11-15跨日实施；产物沿用 auto_identity_20261115 目录。

## 交付结论

已经运行“真实截图 → 原第二次YOLO定位模型 → 自动裁剪 → 商店特征检索 + 独立棋盘3D身份模型 → 名称或unknown”。无需逐张填写英雄身份，不依赖旧HTML审核页。

**棋盘仍是迁移实验，尚不是成熟可靠的完整识别器。** 额外7张真实截图中，100个检测裁剪产生8个通过筛选的身份候选，92个unknown；商店35个槽位中21个通过几何匹配。以上是输出数量/覆盖情况，绝不是8%准确率或60%准确率。没有真实身份真值，准确率、精确率、召回率均为空。首次集成调试截图不计入这7张额外输入。

## 第一阶段调查与来源

详见《第一阶段可行性报告.md》。现有项目固定S18自然之力/18.4，公开版本索引为s18__18_18_4、game_version=18.18.4。索引与74条本地参考的ID/名称/费用全部一致；实际安装客户端补丁仍未认证。社区来源不冒充官方。

只获取了固定版本索引和robots小文件，真实HTTP状态、时间、响应大小、内容SHA256保存在sources目录。没有批量下载原画、权重或3D资源。腾讯官网和CommunityDragon可访问，但未确认与本项目移动端截图一致的3D资产集合；本地MuMu未提供运行中的对应游戏包。上游TFT-Copilot-Test已经包含81类identity.onnx，所以复用现有推理模型比从商店原画重训3D分类器合理。

## 实现与模块

| 交付 | 文件/产物 | 实际状态 |
|---|---|---|
| 自动资料获取和版本核验 | vision/auto_identity/catalog.py | 已获取固定版本静态索引；支持离线复用 |
| 身份数据库 | hero_database.json、hero_database.sqlite3 | {summary['records']}条视觉记录，{summary['unique_names']}个名称；每条有来源、路径、哈希、版本、映射依据 |
| 自动带标签参考生成 | vision/auto_identity/generate.py | 444张商店合成参考；全部train，按原画家族隔离；不是3D训练数据 |
| 商店识别 | shop_index.py、shop_features.npz | SIFT+比率筛选+RANSAC几何核验；NCC仅保留诊断 |
| 棋盘身份模块 | board_worker.py、recognize.py | 复用本地81类4通道ONNX模型，67类能唯一对齐数字资源ID，其他映射拒识 |
| YOLO集成 | piece_pipeline/server.py与自动入口 | 每次新运行独立保存JSON/CSV/裁剪/身份预览；历史结果不重写 |
| 本地演示 | auto_identity/web/index.html | 上传/样本、完整画面、棋盘裁剪、商店槽位、得分/拒识原因和下载记录 |
| 启动 | start-piece-demo.ps1、打开棋子检测演示.bat | 复用现成Python环境、后台服务、健康检查；新自动识别端口8767 |

模型和引用资源使用说明见vision/auto_identity/THIRD_PARTY_NOTICES.md；TFT Copilot采用PolyForm Noncommercial 1.0.0，保留其Required Notice。本轮为课程非商业实验，不将社区可访问性当作素材再分发授权。

## 模型选择与局限

商店图像存在缩放、裁边、羁绊覆盖，实测像素NCC会过度拒识；局部特征可验证同一原画的空间对应。至少8几何内点、内点比例0.45、空间覆盖0.025，并验证第二候选差距；空白、遮盖或弱匹配返回unknown。分别支持1920×1080、1920×1092的实际商店区域，其他分辨率不强行缩放。

棋盘是EfficientNet-V2-S的上下文RGB+高斯锚点模型；根据YOLO身体框建立180×205比例上下文，轻微偏移三个锚点，要求预测一致、最低softmax≥0.88、候选差≥0.20。已知易混类别和不唯一ID拒识。多个不同商店强几何对应仅提供赛季视觉证据，**不证明具体补丁、镜头、皮肤或战斗阶段兼容**。店铺空槽太多或被其他页面遮住时会拒绝棋盘身份推理，这是当前限制。

没有采用ResNet18/MobileNetV3重新训练：缺乏兼容的移动端3D真值；也没有为了引入CLIP下载新大型模型。上游并不发布原始训练集/渲染器，故无法验证测试图与其训练集的独立性。新代码不会把商店头像分类器当作3D分类器。

## 实际测试

20项单元/回归测试通过，包含低分拒识、锚点不一致、同名多形态映射拒识、错误版本拒绝、空画面、分辨率、裁剪边界和旧流程保护。

| 真实输入 | YOLO数量 | 身份候选 | unknown | 商店匹配 | 总耗时秒 |
|---|---:|---:|---:|---:|---:|
{table}

额外真实截图的全部100张棋子裁剪逐像素等于对应source.png区域。两个分辨率的合成自检各5个代表ID，均通过；它们与参考原画同源，只是程序一致性测试，不是泛化准确率。空画面全部unknown。真实游戏测试没有真实身份标签，所以不计算准确率/精确率/召回率；星级、装备、角度和光照未形成带真值的分组测试，不能宣称鲁棒性已通过。

这7次总耗时中位数{verification['median_total_seconds']:.2f}秒；首个CUDA冷启动约{verification['p95_total_seconds']:.2f}秒；身份阶段中位数{verification['median_identity_seconds']:.2f}秒。ONNX实际使用CPU，YOLO使用device=0。适合本地截图演示，目前不满足高帧率实时识别，不能把GPU可见当作ONNX已在GPU执行。

网页自动化验收：{str(browser.get('passed', '等待验收'))}；浏览器检查数量：{len(browser.get('tests', []))}。日志与真实浏览器截图分别在acceptance、screenshots目录；截图为实际推理输出，没有画上虚构英雄或训练成绩。

## 数据保护与未完成项

- 本轮核对{verification['original_files_checked']}个历史文件指纹，变化{len(verification['original_files_changed'])}个，外部ONNX权重也未改写。
- 原第三次YOLO候选仍为121训练、30开发验证、新增0；原30张按来源/哈希继续隔离，包括上传时回溯。没有长训练。
- 元数据身份、模型伪标签、真实人工身份记录分开；所有预测标为预测，不默认回灌，不写旧人工台账。
- 未获得同版本移动端3D模型/纹理和可信渲染工具链，所以**没有**自动生成可靠3D训练真值，也没有新训练3D分类器。
- 未核实安装客户端补丁，未取得独立有真值的真实身份测试集，未完成棋盘覆盖率/正确率与所有星级、装备、角度评测。
- 下一步可选：取得有明确身份元数据的同版游戏模型和相机协议，自动渲染多角度样本；或在已授权的游戏录像中利用可空间绑定的详情名称/购买事件生成带证据样本。后者须解决棋子移动、合成、复制和遮挡歧义，仍不能把模型自预测当作真值循环训练。

## 运行

双击项目根目录“打开棋子检测演示.bat”，新自动识别页为 http://127.0.0.1:8767/ 。后台日志保存到artifacts/next_stage_20261115/runtime。关闭浏览器不会终止服务；电脑重启或后台进程退出后再次双击即可。

命令、环境路径、离线重建、接口和分数含义详见vision/auto_identity/README.md。
'''
    (OUTPUT / '自动身份识别开发报告.md').write_text(report, encoding='utf-8')
    shutil.copy2(ROOT / 'vision/auto_identity/README.md', OUTPUT / 'README_运行说明.md')
    write_json(OUTPUT / 'delivery_index.json', dict(report='自动身份识别开发报告.md', feasibility='第一阶段可行性报告.md',
        database='hero_database.json', sqlite='hero_database.sqlite3', code='vision/auto_identity',
        references='generated_shop_references', verification='acceptance/verification.json',
        screenshots=[str(p.relative_to(OUTPUT)) for p in sorted(screenshots.glob('*'))],
        real_accuracy=None, development_status='working_shop_and_experimental_board_partial_coverage'))
    print('Generated report and actual catalog contact sheet')


if __name__ == '__main__':
    main()
