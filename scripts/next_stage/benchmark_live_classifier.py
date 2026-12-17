# -*- coding: utf-8 -*-
"""A/B single-frame latency benchmark for live Engine with vs without linear classifier."""

import json
import statistics
import sys
import time
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.live.core import DEFAULT_LINEAR_CLASSIFIER, Engine

OUT_DIR = PROJECT_ROOT / "deliverables" / "第8次修订与第9次补全_20261217"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark(label: str, linear_clf, profile: dict, archived_source: Path, v16_frames: list, tmp_frame: Path):
    t0 = time.perf_counter()
    engine = Engine(linear_classifier=linear_clf)
    load_s = round(time.perf_counter() - t0, 3)

    archived_runs = []
    with Image.open(archived_source) as im:
        rgb = im.convert("RGB")
        for i in range(3):
            res = engine.process(rgb, profile, tmp_frame)
            archived_runs.append({
                "run_index": i,
                "inference_seconds": res["inference_seconds"],
                "timing_breakdown": res["timing_breakdown"],
                "piece_count": len(res["pieces"]),
                "accepted_pieces": sum(1 for r in res["pieces"] if r.get("accepted")),
                "equipment_slots": len(res["equipment"]),
                "shop_accepted": sum(1 for r in res["shop"].get("results", []) if r.get("accepted")),
            })

    engine.reset()
    v16_runs = []
    for fpath in v16_frames:
        with Image.open(fpath) as im:
            rgb = im.convert("RGB")
            res = engine.process(rgb, profile, tmp_frame)
            v16_runs.append({
                "frame": fpath.name,
                "inference_seconds": res["inference_seconds"],
                "timing_breakdown": res["timing_breakdown"],
                "piece_count": len(res["pieces"]),
                "accepted_pieces": sum(1 for r in res["pieces"] if r.get("accepted")),
                "equipment_slots": len(res["equipment"]),
                "shop_accepted": sum(1 for r in res["shop"].get("results", []) if r.get("accepted")),
            })

    warm_arch = [r["inference_seconds"] for r in archived_runs[1:]]
    v16_inf = [r["inference_seconds"] for r in v16_runs]
    v16_clf_ms = [r["timing_breakdown"]["identity_classifier_seconds"] * 1000.0 for r in v16_runs]
    v16_feat_ms = [r["timing_breakdown"]["identity_feature_seconds"] * 1000.0 for r in v16_runs]

    return {
        "mode": label,
        "linear_classifier_enabled": engine.linear_classifier is not None,
        "linear_classifier_path": engine.linear_classifier["path"] if engine.linear_classifier else None,
        "linear_classifier_sha256": engine.linear_classifier["sha256"] if engine.linear_classifier else None,
        "model_load_seconds": load_s,
        "archived_frame_runs": archived_runs,
        "archived_warm_mean_seconds": round(statistics.mean(warm_arch), 3),
        "video16_5_prep_frames_runs": v16_runs,
        "video16_mean_seconds": round(statistics.mean(v16_inf), 3),
        "video16_median_seconds": round(statistics.median(v16_inf), 3),
        "video16_min_seconds": round(min(v16_inf), 3),
        "video16_max_seconds": round(max(v16_inf), 3),
        "video16_identity_feature_mean_ms": round(statistics.mean(v16_feat_ms), 2),
        "video16_classifier_head_mean_ms": round(statistics.mean(v16_clf_ms), 3),
    }


def main():
    profile = json.loads((PROJECT_ROOT / "vision" / "live" / "profile.json").read_text(encoding="utf-8"))
    archived_source = PROJECT_ROOT / "artifacts/capture11_direct_20261124_v4/runs/20261124T090505Z_c64a7706/source.png"

    # Pick 5 evenly spaced Video 16 preparation frames
    prep_json = PROJECT_ROOT / "artifacts/blind_video16_20261214/independent_annotation/exports/video16_prep_annotations_20261214.json"
    prep_data = json.loads(prep_json.read_text(encoding="utf-8"))
    frames_dir = PROJECT_ROOT / "artifacts/blind_video16_20261214/frames"
    # Support both list/dict structures in export json
    prep_frame_names = []
    if isinstance(prep_data, dict):
        if "frames" in prep_data:
            fobj = prep_data["frames"]
            if isinstance(fobj, dict):
                prep_frame_names = sorted(fobj.keys())
            elif isinstance(fobj, list):
                prep_frame_names = [f.get("frame") or f.get("image") or f.get("filename") for f in fobj]
        elif "annotations" in prep_data and isinstance(prep_data["annotations"], dict):
            prep_frame_names = sorted(prep_data["annotations"].keys())
    v16_paths = []
    for name in prep_frame_names:
        if not name:
            continue
        p = frames_dir / Path(str(name)).name
        if p.is_file():
            v16_paths.append(p)
    if len(v16_paths) >= 5:
        idxs = [0, len(v16_paths)//4, len(v16_paths)//2, (3*len(v16_paths))//4, len(v16_paths)-1]
        v16_sample = [v16_paths[i] for i in idxs]
    else:
        v16_sample = sorted(frames_dir.glob("*.jpg"))[:5]

    tmp_frame = OUT_DIR / "_tmp_benchmark_frame.png"
    res_baseline = run_benchmark("baseline_1nn_3view", None, profile, archived_source, v16_sample, tmp_frame)
    res_hybrid = run_benchmark("integrated_hybrid_linear_1view", DEFAULT_LINEAR_CLASSIFIER, profile, archived_source, v16_sample, tmp_frame)
    if tmp_frame.exists():
        tmp_frame.unlink()

    report = {
        "note": "含/不含轻量线性分类器的单帧推理耗时实测（不含 ADB 截屏与浏览器传输；因 S18 已停服，基于历史真实对局帧及第 16 段独立录像 5 个准备帧离线实测）。",
        "archived_source": str(archived_source.relative_to(PROJECT_ROOT)),
        "video16_sample_frames": [p.name for p in v16_sample],
        "baseline_without_classifier": res_baseline,
        "integrated_with_linear_classifier": res_hybrid,
    }
    out_path = OUT_DIR / "live_classifier_latency_benchmark.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== Saved:", out_path)
    for k in ("baseline_without_classifier", "integrated_with_linear_classifier"):
        d = report[k]
        print(
            f"[{d['mode']}] load={d['model_load_seconds']}s | "
            f"archived_warm_mean={d['archived_warm_mean_seconds']}s | "
            f"v16_mean={d['video16_mean_seconds']}s (med={d['video16_median_seconds']}s, min={d['video16_min_seconds']}s, max={d['video16_max_seconds']}s) | "
            f"feat={d['video16_identity_feature_mean_ms']}ms | clf_head={d['video16_classifier_head_mean_ms']}ms"
        )


if __name__ == "__main__":
    main()
