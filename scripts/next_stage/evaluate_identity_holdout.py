"""Evaluate the frozen identity model on the human-reviewed holdout manifest."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--worker-python", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    model_config = json.loads((args.model / "model_config.json").read_text(encoding="utf-8"))
    source_root = Path(model_config["source_group_root"]) / "sources"
    for item in entries:
        source = Path(item["source_path"])
        if not source.is_file():
            candidate = source_root / (item["source_ids"][0] + ".jpg")
            if candidate.is_file():
                source = candidate
        groups[str(source)].append(item)
    tasks = []
    for source, rows in groups.items():
        with Image.open(source) as im:
            width, height = im.size
        records = []
        for r in rows:
            box = list(map(float, r["xyxy"]))
            if box[2] > width or box[3] > height:
                sx, sy = width / 1920.0, height / 1080.0
                box = [round(box[0] * sx), round(box[1] * sy),
                       round(box[2] * sx), round(box[3] * sy)]
            records.append({"id": r["crop_id"], "xyxy": box})
        tasks.append({"image": source, "records": [
            record for record in records
        ]})
    request = {"model_directory": str(args.model.resolve()), "tasks": tasks}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdout_request.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=str(Path.cwd()))
    proc = subprocess.run([str(args.worker_python), "-m", "vision.auto_identity.pilot_worker"],
                          input=json.dumps(request), text=True, capture_output=True,
                          encoding="utf-8", cwd=Path.cwd(), env=env, timeout=900)
    (out / "worker.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    result = json.loads(proc.stdout)
    truth = {r["crop_id"]: r for r in entries}
    rows = []
    for task in result["tasks"]:
        for pred in task["records"]:
            gt = truth[pred["id"]]
            rows.append({"crop_id": pred["id"], "source": task["image"],
                         "truth": gt["hero_name"], "predicted": pred["hero_name"],
                         "accepted": pred["accepted"], "score": pred["score"],
                         "margin": pred["margin"], "support": pred["reference_similarity"],
                         "correct_if_named": bool(pred["accepted"] and pred["hero_name"] == gt["hero_name"]),
                         "truth_id": gt["hero_id"], "predicted_id": pred["hero_id"]})
    named = [r for r in rows if r["accepted"]]
    correct_named = [r for r in named if r["correct_if_named"]]
    exact = [r for r in rows if r["predicted"] == r["truth"]]
    report = {
        "samples": len(rows), "named": len(named), "unknown": len(rows) - len(named),
        "named_precision": len(correct_named) / len(named) if named else None,
        "coverage": len(named) / len(rows) if rows else None,
        "exact_accuracy_including_unknown_as_wrong": len(exact) / len(rows) if rows else None,
        "confusion": {name: dict(Counter(r["predicted"] for r in rows if r["truth"] == name))
                      for name in sorted({r["truth"] for r in rows})},
        "warning": "This is the existing reviewed holdout and is not a new-game test; report selection bias.",
    }
    (out / "holdout_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(rows[0]) if rows else ["crop_id"]
    with (out / "holdout_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (out / "holdout_report.md").write_text(
        "# 已审核留出集身份评估\n\n"
        f"样本 {len(rows)}；输出名字 {len(named)}；unknown {len(rows)-len(named)}。\n\n"
        f"输出名字中的正确率（precision）：{report['named_precision']:.2%}；覆盖率：{report['coverage']:.2%}；\n\n"
        "该结果来自既有人工审核留出集，可用于比较优化前后，但不能替代第11次新对局的独立真实测试。\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
