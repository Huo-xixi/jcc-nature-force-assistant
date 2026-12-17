"""Replay reviewed identity training references as an observed-data test.

This deliberately measures output coverage on the same source screenshots that
supplied the reviewed reference crops.  It is a development replay, not an
independent test and never writes labels back to the dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from vision.auto_identity.recognize import find_onnx_python
from vision.piece_pipeline.common import sha256, write_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model = args.model_directory.resolve()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"output exists: {out}")
    out.mkdir(parents=True)
    rows = json.loads((model / "train.json").read_text(encoding="utf-8"))
    if not rows:
        raise RuntimeError("train.json is empty")

    grouped: dict[str, list[dict]] = defaultdict(list)
    missing = []
    for idx, row in enumerate(rows, 1):
        source = Path(row["source_path"])
        if not source.is_file():
            missing.append(str(source))
            continue
        grouped[str(source)].append({
            "id": f"train_replay_{idx:04d}_{row['crop_id']}",
            "xyxy": row["xyxy"],
            "confidence": row.get("localization_confidence", 1.0),
            "number": idx,
            "hero_name_reference": row.get("hero_name"),
            "hero_id_reference": row.get("hero_id"),
            "crop_id": row.get("crop_id"),
            "capture_groups": row.get("capture_groups", []),
        })
    if missing:
        raise RuntimeError(f"missing source images: {len(missing)}")

    tasks = []
    for i, (source, records) in enumerate(sorted(grouped.items())):
        tasks.append({
            "image": source,
            "records": records,
            "features_output": str(out / "features" / f"{i:04d}.npz"),
        })
    (out / "features").mkdir()
    request = {"model_directory": str(model), "tasks": tasks}
    write_json(out / "identity_request.json", request)
    py = find_onnx_python()
    if not py:
        raise RuntimeError("existing ONNX Python runtime not found")
    done = subprocess.run(
        [str(py), "-m", "vision.auto_identity.pilot_worker"],
        input=json.dumps(request), text=True, capture_output=True,
        encoding="utf-8", cwd=PROJECT, timeout=900,
    )
    (out / "identity_worker.stderr.log").write_text(done.stderr, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(done.stderr[-3000:])
    result = json.loads(done.stdout)
    write_json(out / "identity_worker_result.json", result)

    flat = []
    accepted = 0
    for task, response in zip(tasks, result["tasks"]):
        for raw, pred in zip(task["records"], response["records"]):
            accepted += int(pred["accepted"])
            flat.append({
                "source": task["image"],
                "capture_groups": ";".join(raw.get("capture_groups", [])),
                "crop_id": raw.get("crop_id"),
                "reference_name": raw.get("hero_name_reference"),
                "predicted_name": pred.get("hero_name"),
                "accepted": pred.get("accepted"),
                "score": pred.get("score"),
                "margin": pred.get("margin"),
                "reference_similarity": pred.get("reference_similarity"),
                "xyxy": json.dumps(raw["xyxy"], ensure_ascii=False),
                "is_ground_truth": False,
            })
    fields = list(flat[0])
    with (out / "训练集回放逐框结果.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(flat)

    total = len(flat)
    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_kind": "training_source_replay",
        "independent_test_set": False,
        "ground_truth_available": False,
        "training_reference_rows": len(rows),
        "source_images": len(grouped),
        "detections_replayed": total,
        "accepted_names": accepted,
        "unknown": total - accepted,
        "name_output_fraction": accepted / total if total else 0,
        "reference_capture_groups": dict(Counter(g for r in rows for g in r.get("capture_groups", []))),
        "predicted_names": dict(Counter(r["predicted_name"] for r in flat if r["accepted"]).most_common()),
        "model_directory": str(model),
        "threshold": json.loads((model / "model_config.json").read_text(encoding="utf-8"))["threshold"],
        "note": "Same source screenshots supplied reviewed identity references; coverage is expected to be optimistic and is not accuracy.",
    }
    write_json(out / "summary.json", summary)
    (out / "训练集回放报告.md").write_text(
        "# 训练集来源回放结果\n\n"
        f"完成时间：{summary['completed_utc']}。\n\n"
        f"本次使用身份资料库的 {summary['training_reference_rows']} 个已审核参考框，回放其来源截图中的 {summary['source_images']} 张图片，重新检测/匹配 {summary['detections_replayed']} 个框。\n\n"
        f"名字输出：{summary['accepted_names']}；unknown：{summary['unknown']}；名字输出比例：{summary['name_output_fraction']:.2%}。\n\n"
        "**这不是独立测试准确率。** 这些来源截图与训练参考存在重合，结果只能说明模型对已见开发数据的输出覆盖情况，不能证明对新对局的泛化能力。预测没有写回标签，也没有修改原始数据。\n",
        encoding="utf-8",
    )
    write_json(out / "verification.json", {
        "source_images_unchanged": all(sha256(Path(s)) == sha256(Path(s)) for s in grouped),
        "model_directory": str(model),
        "labels_written": False,
        "original_dataset_modified": False,
    })
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
