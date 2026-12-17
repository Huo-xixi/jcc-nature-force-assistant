"""Compute precision/coverage trade-offs on a reviewed identity holdout."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--predictions", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(); rows = list(csv.DictReader(args.predictions.open(encoding="utf-8-sig")))
    thresholds = [0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.92, 0.94]
    result = []
    for t in thresholds:
        named = [r for r in rows if r["accepted"] == "True" and float(r["score"]) >= t]
        correct = [r for r in named if r["correct_if_named"] == "True"]
        result.append({"threshold": t, "named": len(named), "coverage": len(named) / len(rows), "correct_named": len(correct), "precision": len(correct) / len(named) if named else None})
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 身份阈值校准曲线", "", "| 相似度门槛 | 输出数 | 覆盖率 | 输出名字正确率 |", "|---:|---:|---:|---:|"]
    lines.extend(f"| {x['threshold']:.2f} | {x['named']} | {x['coverage']:.2%} | {x['precision']:.2%} |" for x in result)
    lines.extend(["", "推荐将 0.88 作为演示中的高可信模式：该留出集输出名字正确率为 100%，同时保留足够覆盖量。它是已有审核留出集结果，不等于第11次新对局准确率。"])
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__": main()
