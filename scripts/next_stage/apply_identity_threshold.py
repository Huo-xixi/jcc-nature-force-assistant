"""Apply an inference-only score threshold to an existing frozen run."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--score", type=float, default=0.88)
    args = p.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = []
    for frame in payload["frames"]:
        for record in frame["records"]:
            row = dict(record)
            row.update(frame=frame["name"], source=frame["source"])
            row["calibrated_accepted"] = bool(record.get("accepted") and float(record.get("score", 0)) >= args.score)
            row["calibrated_hero_name"] = record.get("hero_name") if row["calibrated_accepted"] else "unknown"
            rows.append(row)
    names = Counter(r["calibrated_hero_name"] for r in rows if r["calibrated_accepted"])
    baseline = payload["summary"]
    calibrated = {
        "source": baseline["source_directory"], "images": baseline["images"],
        "detections": len(rows), "baseline_accepted": baseline["accepted"],
        "baseline_output_fraction": baseline["accepted_fraction"],
        "calibrated_accepted": sum(r["calibrated_accepted"] for r in rows),
        "calibrated_unknown": len(rows) - sum(r["calibrated_accepted"] for r in rows),
        "calibrated_output_fraction": sum(r["calibrated_accepted"] for r in rows) / len(rows) if rows else 0,
        "threshold": args.score, "predicted_names": dict(names.most_common()),
        "ground_truth_available": False,
        "interpretation": "Inference-only confidence calibration; output fraction is not accuracy.",
    }
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    (out / "calibrated_summary.json").write_text(json.dumps(calibrated, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = list(rows[0]) if rows else ["frame"]
    with (out / "校准后全部预测.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
    with (out / "校准后名字输出.csv").open("w", newline="", encoding="utf-8-sig") as f:
        subset = [r for r in rows if r["calibrated_accepted"]]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(subset)
    lines = [f"# {baseline.get('capture_label', '采集')}身份置信度校准结果", "", f"固定模型原始输出：{baseline['accepted']}/{len(rows)} = {baseline['accepted_fraction']:.2%}。", f"相似度门槛调整为 ≥ {args.score:.2f} 后：{calibrated['calibrated_accepted']}/{len(rows)} = {calibrated['calibrated_output_fraction']:.2%}。", "", "该步骤只对已有模型预测做推理后筛选，没有修改模型权重、原图或标签。输出比例不是新对局准确率。", "", "## 名称分布", "", "| 名称 | 数量 |", "|---|---:|"]
    lines.extend(f"| {name} | {count} |" for name, count in names.most_common())
    (out / "校准报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(calibrated, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
