"""Build a conservative temporal-consensus view over frozen identity predictions.

This is an evaluation/reporting layer only. It never changes source images,
labels, model weights, or the original results.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def iou(a, b):
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (aa + ab - inter) if aa + ab - inter else 0.0


def center_distance(a, b):
    ax = (float(a[0]) + float(a[2])) / 2
    ay = (float(a[1]) + float(a[3])) / 2
    bx = (float(b[0]) + float(b[2])) / 2
    by = (float(b[1]) + float(b[3])) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def attach_tracks(frames, iou_threshold=0.35, max_center_distance=100.0):
    tracks = []
    previous = []
    for frame_index, frame in enumerate(frames):
        current = []
        for record_index, record in enumerate(frame.get("records", [])):
            best = None
            best_key = (-1.0, float("inf"))
            for track_id, last_frame_index, last_record in previous:
                if frame_index - last_frame_index > 2:
                    continue
                overlap = iou(last_record["xyxy"], record["xyxy"])
                distance = center_distance(last_record["xyxy"], record["xyxy"])
                key = (overlap, -distance)
                if overlap >= iou_threshold and distance <= max_center_distance and key > best_key:
                    best_key = key
                    best = track_id
            if best is None:
                best = len(tracks)
                tracks.append([])
            item = dict(record, frame_index=frame_index, frame_name=frame["name"], record_index=record_index)
            tracks[best].append(item)
            current.append((best, frame_index, record))
        previous = current
    return tracks


def consensus_for_track(track, min_frames=3, min_support=2, min_score=0.86):
    accepted = [r for r in track if r.get("accepted") and r.get("hero_name") not in (None, "unknown")]
    by_name = defaultdict(list)
    for row in accepted:
        by_name[row["hero_name"]].append(row)
    if not by_name:
        return dict(status="unknown", hero_name="unknown", support=0, track_length=len(track), mean_score=None)
    hero, support_rows = max(by_name.items(), key=lambda kv: (len(kv[1]), sum(float(x.get("score", 0)) for x in kv[1])))
    scores = [float(x.get("score", 0)) for x in support_rows]
    distinct_frames = len({x["frame_index"] for x in support_rows})
    mean_score = sum(scores) / len(scores)
    if distinct_frames >= min_frames and len(support_rows) >= min_support and mean_score >= min_score:
        status = "temporal_consensus"
    else:
        status = "single_or_weak"
    return dict(status=status, hero_name=hero if status == "temporal_consensus" else "unknown",
                candidate_name=hero, support=len(support_rows), distinct_frames=distinct_frames,
                track_length=len(track), mean_score=round(mean_score, 6),
                score_min=round(min(scores), 6), score_max=round(max(scores), 6),
                frame_names=[x["frame_name"] for x in support_rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-frames", type=int, default=3)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--min-score", type=float, default=0.86)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    frames = payload["frames"]
    tracks = attach_tracks(frames)
    summaries = [consensus_for_track(t, args.min_frames, args.min_support, args.min_score) for t in tracks]
    accepted = [s for s in summaries if s["status"] == "temporal_consensus"]
    baseline_accepted = sum(1 for f in frames for r in f.get("records", []) if r.get("accepted"))
    baseline_detections = sum(len(f.get("records", [])) for f in frames)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, summary in enumerate(summaries):
        rows.append(dict(track_id=index, **summary, source="model_prediction", is_ground_truth=False))
    fieldnames = sorted({key for row in rows for key in row}) if rows else ["track_id", "status"]
    with (out / "时序一致性轨迹.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    names = Counter(s["hero_name"] for s in accepted)
    report = {
        "input_results": str(args.results),
        "tracks": len(tracks),
        "detections": baseline_detections,
        "baseline_accepted_detections": baseline_accepted,
        "temporal_consensus_tracks": len(accepted),
        "temporal_consensus_names": dict(names.most_common()),
        "parameters": {"min_frames": args.min_frames, "min_support": args.min_support,
                       "min_score": args.min_score, "iou_threshold": 0.35,
                       "max_center_distance": 100.0},
        "ground_truth_available": False,
        "interpretation": "Temporal consensus is a conservative confidence filter, not a measured accuracy score.",
    }
    (out / "temporal_consensus.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# {payload['summary'].get('capture_label', '采集')}时序一致性分析", "", f"检测框：{baseline_detections}；冻结模型单帧名字输出：{baseline_accepted}；", f"时序一致性轨迹：{len(accepted)}。", "", "这些轨迹来自模型预测，尚无完整人工身份真值，因此不能称为准确率。时序一致性只提供连续帧中的预测支持证据，位置关联仍可能出现身份切换。", "", "## 名称分布", "", "| 名称 | 连续轨迹数 |", "|---|---:|"]
    lines.extend(f"| {name} | {count} |" for name, count in names.most_common())
    (out / "时序一致性报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
