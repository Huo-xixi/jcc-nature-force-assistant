"""Create an explicitly labelled candidate-display view for a frozen run."""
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
    p.add_argument("--score", type=float, default=0.75)
    args = p.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = []
    for frame in payload["frames"]:
        for rec in frame["records"]:
            score = float(rec.get("score", 0))
            if score < args.score or not rec.get("candidate_name"):
                continue
            rows.append({
                "frame": frame["name"], "source": frame["source"], "number": rec["number"],
                "candidate_name": rec["candidate_name"], "score": score,
                "margin": rec.get("margin"), "support": rec.get("reference_similarity"),
                "strict_accepted": rec.get("accepted", False), "crop": rec.get("crop"),
                "display_status": "candidate_identity", "is_ground_truth": False,
            })
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["frame", "candidate_name", "score"]
    with (out / "候选身份展示清单.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    names = Counter(r["candidate_name"] for r in rows)
    detections = sum(len(f.get("records", [])) for f in payload["frames"])
    summary = {
        "capture": payload["summary"].get("capture_label", "第11次采集"),
        "detections": detections, "candidate_count": len(rows),
        "candidate_fraction": len(rows) / detections if detections else 0,
        "score_threshold": args.score, "strict_accepted_inside_candidates": sum(1 for r in rows if r["strict_accepted"]),
        "names": dict(names.most_common()), "ground_truth_available": False,
        "display_semantics": "candidate_identity_only; not a true label and not an accuracy metric",
    }
    (out / "候选展示摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# {summary['capture']}候选身份展示模式", "", f"相似度门槛：≥{args.score:.2f}。候选身份：{len(rows)}/{detections} = {summary['candidate_fraction']:.2%}。", "", "本模式只用于展示模型候选，不满足严格第二来源、多视角和候选冲突条件的结果也会显示。所有条目都不是人工真值，不能称为准确率。", "", "| 候选名称 | 数量 |", "|---|---:|"]
    lines.extend(f"| {name} | {count} |" for name, count in names.most_common())
    (out / "候选展示说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
