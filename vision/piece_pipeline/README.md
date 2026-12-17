# 棋子检测、裁剪与人工身份审核

项目根目录运行`start-piece-demo.ps1`，或使用原训练Python执行：

```powershell
& 'D:\Anaconda\envs\pedestrian-tracking\python.exe' -m vision.piece_pipeline.server --device 0
```

本地页面地址为`http://127.0.0.1:8766/`，`/review`为身份审核，`/audit`为数据审计。

完整说明见[本次运行说明](../../artifacts/next_stage_20261115/README_运行说明.md)，实际结果见[开发报告](../../artifacts/next_stage_20261115/下一阶段开发报告.md)。

`detect.py`只检测chess_piece，不推测英雄；`identity.py`只导出人工明确确认的身份。原图、原始YOLO标注、历史权重均只读。第三次YOLO数据准备独立放在`scripts/next_stage/audit_prepare.py`，不自动训练。
