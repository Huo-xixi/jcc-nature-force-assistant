# 自动身份识别实验

本轮入口在 `vision.auto_identity`，复用既有 YOLO 定位器和本地资料。使用截图，不需要逐张身份标注。商店为原画几何检索；棋盘为现有4通道ONNX模型迁移实验。识别不足输出 `unknown`，绝不根据商店购买列表猜测棋盘身份。

当前只支持 S18 自然之力、项目18.4，来源数据版本为 `s18__18_18_4`（来源 game_version=18.18.4）。这不是当前安装游戏补丁的自动认证。1920×1092和1920×1080有分别定义的商店区域，其余分辨率拒识。棋盘模型原验证域是PC正面备战，本项目移动端迁移尚无真实准确率结论。

## 启动

在 Windows PowerShell 进入项目目录，双击项目已有 `打开棋子检测演示.bat`，或：

```powershell
.\start-piece-demo.ps1 -Device 0 -OpenBrowser
```

网址 `http://127.0.0.1:8767/`，旧版8766服务保留。进程在后台运行，窗口关闭后可再次双击启动。脚本只复用符合版本的服务。代码升级后用 `-Restart`，它只停止PID、命令、监听端口均核验通过的本项目进程。日志记录在 `artifacts/next_stage_20261115/runtime`。若端口被其他应用占用，可增加 `-Port 8768`。

## 资料重建与离线运行

使用已存在的YOLO环境，不用系统默认Python：

```powershell
$py = 'D:\Anaconda\envs\pedestrian-tracking\python.exe'
& $py -m vision.auto_identity.catalog
& $py -m vision.auto_identity.shop_index
& $py -m vision.auto_identity.generate --output artifacts/auto_identity_20261115/generated_shop_references_new
& $py -m vision.auto_identity.recognize 'D:\path\screenshot.png' --device 0
```

`catalog`默认离线复用已保存的公开版本索引；需要重新获取时才加 `--refresh-index`，限4MB，只访问已固定的公开静态地址并检查robots和版本。不下载原画、模型或其他赛季。重建数据库后必须重建特征索引。原始数据库、模板、标签及权重不改变；产生的数据位于新的 artifacts 子目录。

ONNX通过现有 `D:/创新实践课程/TFT-Copilot-Test/.venv/Scripts/python.exe` 子进程运行，使用CPU，不重装torch或CUDA。可用环境变量 `GOLDEN_ONNX_PYTHON`指定其他已有ONNX环境。外部权重缺失时返回unknown并报告原因。原始模型和名称表路径及SHA256写入数据库。

## 输出和分数

- `hero_database.json/.sqlite3`：74条带版本的视觉身份记录、65个名称，数字资源ID和模型apiName的映射依据。81模型类中67类唯一映射，其余拒识。
- `generated_shop_references`：444张资源元数据带标签的商店合成参考，全部作为train；同一原画的变体不拆进验证集。没有独立验证分数，没有3D训练真值。
- `shop_features.npz`：自动SIFT特征索引，几何核验至少8内点、内点比例≥0.45、空间覆盖≥0.025，并检查第二候选差距。
- 每次新推理目录：原始副本、定位框裁剪、商店裁剪、检测预览、身份预览、JSON/CSV。定位置信度、身份softmax得分、商店几何支持分别记录；任何数值都不冒充识别正确率。
- 棋盘需至少两个不同商店强几何对应提供赛季视觉证据，再运行3D模型；这不能验证具体补丁。三个轻微偏移锚点需同类、最低softmax≥0.88、候选差≥0.20；已知易混类和映射未决拒识。战斗、遮挡、特殊皮肤、星级、复制体和未知赛季仍可能误识，实验预测不会自动用于训练。
- 没有同版移动端3D模型和纹理、相机及渲染工具链，所以本轮未伪造3D训练资料。上游也不公开其训练集，不能确认真实截图与上游训练完全独立。

`/review`保留旧工具供历史兼容，自动流程不进入该页、不要求填写英雄名称。所有新预测的 `identity_origin`、`is_pseudo_label`独立标记，不写入旧人工审核台账。原30张开发验证图按哈希继续保护。

## 验证

```powershell
& $py -m unittest vision.auto_identity.test_identity vision.piece_pipeline.tests.test_pipeline vision.tests.test_one_cost_recognition -v
& $py scripts/next_stage/verify_auto_identity.py
& 'D:\Node.js\node.exe' scripts/next_stage/browser_auto_identity.cjs
```

详见 `artifacts/auto_identity_20261115/第一阶段可行性报告.md`、`自动身份识别开发报告.md`、`acceptance/`和`screenshots/`。来源与非商业使用署名见同目录 `THIRD_PARTY_NOTICES.md`。
