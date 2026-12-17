"""Offline full-pipeline precomputation for S18 archived replay (Phase Gate + v2/v3 + Shop Filter + Equipment + 38 Lineups).

Non-destructive: reads frozen results.json and extracted frames, writes into `<artifact_dir>/offline_replay_v3/`.
"""
import argparse
from collections import Counter
import copy
import datetime
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from vision.phase_gate import classify_frame
from vision.v3_filters import (
    V3FilterConfig,
    apply_v3_filters_to_prep_frames,
    box_iou,
    canonical_name,
    green_hp_pixels_above,
    in_valid_prep_roi,
)
from vision.auto_identity.catalog import OUTPUT as SHOP_OUTPUT
from vision.auto_identity.recognize import recognize_shop, shop_regions
from vision.auto_identity.shop_index import match_artwork
from vision.recognize_shop import _features, _similarity, load_templates
from vision.live.core import Equipment
from vision.live.recommend import Lineups


def check_shop_visible_and_slot_occupied(img_bgr: np.ndarray, slot_xywh: tuple[int, int, int, int, int]) -> tuple[bool, bool, dict]:
    """Fast CPU pre-filter (<0.5 ms) to detect whether the shop bar is visible and whether a slot holds a card."""
    x, y, w, h, art_h = slot_xywh
    # 1. Shop bar visible check: bottom-left "购买经验/刷新" panel (x:275..465, y:875..1055)
    #    During drag-to-sell ("出售以获得X金币") it turns very dark black; during carousel it's bright grass/terrain.
    btn_roi = img_bgr[875:1055, 275:465]
    btn_hsv = cv2.cvtColor(btn_roi, cv2.COLOR_BGR2HSV)
    btn_v_mean = float(np.mean(btn_hsv[:, :, 2]))
    # "购买经验" blue-cyan button has distinctive teal/cyan pixels (H 85..118, S>50, V>60)
    teal_btn = float(np.mean(
        (btn_hsv[:, :, 0] >= 85) & (btn_hsv[:, :, 0] <= 118)
        & (btn_hsv[:, :, 1] >= 45) & (btn_hsv[:, :, 2] >= 55)
    ))
    shop_visible = (btn_v_mean >= 28.0) and (teal_btn >= 0.14)

    # 2. Per-slot empty check: purchased empty slots show uniform dark-teal helmet icon (low std & low saturation)
    art = img_bgr[y + 5:y + 5 + art_h, x + 6:x + w - 4]
    art_hsv = cv2.cvtColor(art, cv2.COLOR_BGR2HSV)
    std_v = float(np.std(art_hsv[:, :, 2]))
    mean_v = float(np.mean(art_hsv[:, :, 2]))
    bright_frac = float(np.mean(art_hsv[:, :, 2] > 95))
    slot_occupied = shop_visible and (std_v >= 24.0) and (mean_v >= 45.0) and (bright_frac >= 0.12)
    return shop_visible, slot_occupied, {
        "btn_v": round(btn_v_mean, 1),
        "teal_btn": round(teal_btn, 3),
        "std_v": round(std_v, 1),
        "mean_v": round(mean_v, 1),
        "bright_frac": round(bright_frac, 3),
    }


def recognize_shop_v3_filtered(pil_img: Image.Image, img_bgr: np.ndarray, db: dict, templates) -> dict:
    """Shop recognition with Shop-Visible + Empty-Slot Pre-Filter before SIFT+RANSAC."""
    t0 = time.perf_counter()
    regions = shop_regions(pil_img.size)
    if not regions:
        return dict(status="unsupported_resolution", results=[], shop_visible=False, slots_evaluated=0, slots_skipped=0, elapsed_ms=0.0)
    valid_ids = {x["hero_id"] for x in db["heroes"]}
    rows = []
    slots_eval = 0
    slots_skip = 0
    shop_vis_any = False
    for i, reg in enumerate(regions):
        x, y, w, h, art_h = reg
        vis, occ, diag = check_shop_visible_and_slot_occupied(img_bgr, reg)
        shop_vis_any = shop_vis_any or vis
        if not occ:
            slots_skip += 1
            rows.append(dict(
                slot_index=i,
                xyxy=[x, y, x + w, y + h],
                hero_id=None,
                hero_name="empty" if vis else "hidden",
                accepted=False,
                filtered_out=True,
                filter_reason="empty_slot" if vis else "shop_hidden_or_dragging",
                similarity=0.0,
                geometric_match={"accepted": False, "inliers": 0, "reason": "skipped_by_v3_prefilter"},
                diagnostics=diag,
            ))
            continue
        slots_eval += 1
        artwork = pil_img.crop((x + 6, y + 5, x + w - 4, y + 5 + art_h))
        rgb, edge = _features(artwork)
        ranked = sorted([(_similarity(rgb, edge, t), t) for t in templates if t.champion_id in valid_ids],
                        key=lambda pair: pair[0], reverse=True)
        score, hero = ranked[0]
        geometry = match_artwork(artwork, db, SHOP_OUTPUT / "shop_features.npz")
        rows.append(dict(
            slot_index=i,
            xyxy=[x, y, x + w, y + h],
            hero_id=geometry["hero_id"],
            hero_name=geometry["hero_name"],
            accepted=geometry["accepted"],
            filtered_out=False,
            filter_reason="evaluated",
            similarity=round(score, 4),
            geometric_match={"accepted": geometry["accepted"], "inliers": geometry["inliers"], "reason": geometry["reason"]},
            diagnostics=diag,
        ))
    return dict(
        status="ok",
        shop_visible=shop_vis_any,
        slots_evaluated=slots_eval,
        slots_skipped=slots_skip,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        results=rows,
    )


def format_v2_records(raw_records: list[dict], thresh: float = 0.75) -> tuple[list[dict], dict]:
    out = []
    champs = Counter()
    for r in raw_records:
        score = float(r.get("score") or 0.0)
        cname = r.get("candidate_name")
        is_cand = (score >= thresh) and bool(cname) and cname != "unknown"
        display = cname if is_cand else "unknown"
        if is_cand:
            champs[display] += 1
        out.append({
            "id": r["id"],
            "xyxy": r["xyxy"],
            "track_id": r.get("track_id"),
            "name": display,
            "accepted": is_cand,
            "score": round(score, 4),
            "margin": round(float(r.get("margin") or 0.0), 4),
            "agreeing_views": int(r.get("agreeing_views") or 0),
            "region": "bench" if r["xyxy"][3] > 690 else "board",
        })
    return out, dict(champs)


def compact_shop(shop_res: dict) -> dict:
    return {
        "status": shop_res.get("status", "ok"),
        "shop_visible": shop_res.get("shop_visible", True),
        "slots_evaluated": shop_res.get("slots_evaluated", len(shop_res.get("results", []))),
        "slots_skipped": shop_res.get("slots_skipped", 0),
        "elapsed_ms": shop_res.get("elapsed_ms", 0.0),
        "results": [
            {
                "slot_index": r["slot_index"],
                "xyxy": r["xyxy"],
                "hero_id": r.get("hero_id"),
                "hero_name": r.get("hero_name") or "unknown",
                "accepted": bool(r.get("accepted")),
                "filtered_out": bool(r.get("filtered_out", False)),
                "filter_reason": r.get("filter_reason", "raw"),
                "inliers": int(r.get("geometric_match", {}).get("inliers", 0)),
                "similarity": round(float(r.get("similarity") or 0.0), 4),
            }
            for r in shop_res.get("results", [])
        ],
    }


def compact_equipment(eq_rows: list[dict]) -> tuple[list[dict], dict]:
    out = []
    counts = Counter()
    for r in eq_rows:
        ok = bool(r.get("accepted")) and not bool(r.get("consumable"))
        name = r.get("name", "unknown")
        if ok and name != "unknown":
            counts[name] += 1
        out.append({
            "slot": r.get("slot"),
            "xyxy": r.get("xyxy"),
            "name": name,
            "accepted": bool(r.get("accepted")),
            "consumable": bool(r.get("consumable", False)),
            "score": round(float(r.get("score") or 0.0), 4),
            "margin": round(float(r.get("margin") or 0.0), 4),
            "stable": ok,
            "stable_name": name if ok else "unknown",
        })
    return out, dict(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts/blind_video16_20261214")
    args = ap.parse_args()

    art_dir = args.artifact_dir.resolve()
    out_dir = art_dir / "offline_replay_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = json.loads((art_dir / "results.json").read_text(encoding="utf-8"))
    profile = json.loads((PROJECT / "vision/live/profile.json").read_text(encoding="utf-8"))
    shop_db = json.loads((SHOP_OUTPUT / "hero_database.json").read_text(encoding="utf-8-sig"))
    templates = load_templates()
    equipment_model = Equipment()
    lineups = Lineups()

    frames = results["frames"]
    print(f"Processing {len(frames)} frames from {art_dir.name}...", flush=True)

    # Pass 1: Phase Gate on all 113 frames + raw v2 shop & equipment
    gate_outputs = []
    triggered_res_frames = []
    triggered_indices = []
    v2_shop_list = []
    v3_shop_list = []
    eq_list = []

    raw_shop_ms_total = 0.0
    v3_shop_ms_total = 0.0
    raw_shop_slots = 0
    raw_shop_accepted = 0
    v3_shop_slots_eval = 0
    v3_shop_slots_skip = 0
    v3_shop_accepted = 0
    v3_shop_accepted_on_prep = 0
    raw_shop_accepted_on_prep = 0

    for i, fr in enumerate(frames):
        fp = art_dir / "frames" / f"{fr['frame_index']:08d}.jpg"
        img_bgr = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_COLOR)
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        gate = classify_frame(img_bgr)
        gate_outputs.append(gate)
        if gate["is_preparation"]:
            triggered_indices.append(i)
            triggered_res_frames.append(fr)

        # Raw v2 shop (always runs on every frame)
        ts0 = time.perf_counter()
        s_raw = recognize_shop(pil_img, shop_db)
        s_raw["elapsed_ms"] = round((time.perf_counter() - ts0) * 1000.0, 2)
        raw_shop_ms_total += s_raw["elapsed_ms"]
        raw_shop_slots += len(s_raw.get("results", []))
        acc_raw = sum(1 for r in s_raw.get("results", []) if r.get("accepted"))
        raw_shop_accepted += acc_raw
        if gate["is_preparation"]:
            raw_shop_accepted_on_prep += acc_raw
        v2_shop_list.append(compact_shop(s_raw))

        # v3 Shop (only runs when Phase Gate triggers, WITH visibility & empty-slot pre-filter)
        if gate["is_preparation"]:
            s_v3 = recognize_shop_v3_filtered(pil_img, img_bgr, shop_db, templates)
            v3_shop_ms_total += s_v3["elapsed_ms"]
            v3_shop_slots_eval += s_v3["slots_evaluated"]
            v3_shop_slots_skip += s_v3["slots_skipped"]
            acc_v3 = sum(1 for r in s_v3["results"] if r.get("accepted"))
            v3_shop_accepted += acc_v3
            v3_shop_accepted_on_prep += acc_v3
            v3_shop_list.append(compact_shop(s_v3))
            # Equipment recognition on triggered prep frame
            eq_rows = equipment_model.recognize(pil_img, profile["equipment"])
            eq_list.append(compact_equipment(eq_rows))
        else:
            v3_shop_slots_skip += 5
            v3_shop_list.append(None)
            eq_list.append(([], {}))

        if (i + 1) % 25 == 0 or (i + 1) == len(frames):
            print(f"  processed {i + 1}/{len(frames)} frames...", flush=True)

    # Pass 2: Run v3 filters on all Phase-Gate-triggered preparation frames
    v3_cfg = V3FilterConfig()
    v3_prep_processed = apply_v3_filters_to_prep_frames(triggered_res_frames, art_dir / "frames", v3_cfg)
    v3_by_idx = {idx: pf for idx, pf in zip(triggered_indices, v3_prep_processed)}

    # Pass 3: Assemble unified replay frames with v2 vs v3 diffs, equipment, shop, and 38-lineup recommendations
    bundle_frames = []
    last_locked_v3 = None
    v3_diff_counts = Counter()

    for i, fr in enumerate(frames):
        sf = i + 1
        gate = gate_outputs[i]
        v2_recs, v2_champs = format_v2_records(fr["records"], 0.75)
        v2_shop = v2_shop_list[i]
        eq_rows, eq_items = eq_list[i]

        # Build v2 recommendation for this frame
        v2_rec_input = {
            "champions": v2_champs,
            "pieces": [],
            "equipment": eq_rows,
            "shop": v2_shop,
        }
        v2_reco = lineups.recommend(v2_rec_input)

        if gate["is_preparation"]:
            pf = v3_by_idx[i]
            kept_ids = {r["id"] for r in pf["records"]}
            orig_by_id = {r["id"]: r for r in fr["records"]}

            v3_recs = []
            v3_champs = Counter()
            for r in pf["records"]:
                orig = orig_by_id[r["id"]]
                orig_score = float(orig.get("score") or 0.0)
                orig_cand = orig.get("candidate_name") if (orig_score >= 0.75 and orig.get("candidate_name") not in (None, "", "unknown")) else None
                new_cand = r.get("v3_candidate_name")
                is_cand = bool(r.get("v3_is_candidate")) and bool(new_cand)

                if is_cand and orig_cand is None:
                    tag = "temporal_rescued"
                elif is_cand and orig_cand != new_cand and canonical_name(orig_cand) == new_cand:
                    tag = "alias_fixed"
                elif is_cand and orig_cand != new_cand:
                    tag = "temporal_corrected"
                elif is_cand:
                    tag = "kept"
                elif orig_cand is not None:
                    tag = "rejected_oov_margin"
                else:
                    tag = "rejected_low_score"
                v3_diff_counts[tag] += 1

                if is_cand:
                    v3_champs[new_cand] += 1
                v3_recs.append({
                    "id": r["id"],
                    "xyxy": r["xyxy"],
                    "track_id": r.get("track_id"),
                    "name": new_cand if is_cand else "unknown",
                    "accepted": is_cand,
                    "v3_tag": tag,
                    "orig_v2_name": orig_cand or "unknown",
                    "score": round(orig_score, 4),
                    "margin": round(float(orig.get("margin") or 0.0), 4),
                    "agreeing_views": int(orig.get("agreeing_views") or 0),
                    "green_hp_pixels": int(r.get("green_hp_pixels", 0)),
                    "region": "bench" if r["xyxy"][3] > 690 else "board",
                })

            filtered_out = []
            for r in fr["records"]:
                if r["id"] not in kept_ids:
                    v3_diff_counts["filtered_non_piece_or_dup"] += 1
                    orig_score = float(r.get("score") or 0.0)
                    orig_cand = r.get("candidate_name") if (orig_score >= 0.75 and r.get("candidate_name") not in (None, "", "unknown")) else "unknown"
                    filtered_out.append({
                        "id": r["id"],
                        "xyxy": r["xyxy"],
                        "orig_v2_name": orig_cand,
                        "score": round(orig_score, 4),
                        "reason": "non_piece_or_duplicate_filtered",
                    })

            v3_shop = v3_shop_list[i]
            v3_rec_input = {
                "champions": dict(v3_champs),
                "pieces": [],
                "equipment": eq_rows,
                "shop": v3_shop,
            }
            v3_reco = lineups.recommend(v3_rec_input)

            v3_state = {
                "triggered": True,
                "retained_from_sample_frame": sf,
                "records": v3_recs,
                "filtered_out": filtered_out,
                "champions": dict(v3_champs),
                "shop": v3_shop,
                "equipment": eq_rows,
                "items": eq_items,
                "recommendations": v3_reco,
            }
            last_locked_v3 = copy.deepcopy(v3_state)
        else:
            # Skipped by Phase Gate: retain latest preparation-phase locked lineup & inventory!
            if last_locked_v3 is not None:
                v3_state = {
                    "triggered": False,
                    "retained_from_sample_frame": last_locked_v3["retained_from_sample_frame"],
                    "records": [],
                    "filtered_out": [],
                    "champions": last_locked_v3["champions"],
                    "shop": last_locked_v3["shop"],
                    "equipment": last_locked_v3["equipment"],
                    "items": last_locked_v3["items"],
                    "recommendations": last_locked_v3["recommendations"],
                }
            else:
                v3_state = {
                    "triggered": False,
                    "retained_from_sample_frame": None,
                    "records": [],
                    "filtered_out": [],
                    "champions": {},
                    "shop": {"status": "skipped", "results": []},
                    "equipment": [],
                    "items": {},
                    "recommendations": {"status": "waiting", "results": [], "reason": "等待进入准备阶段自动触发识别…"},
                }

        bundle_frames.append({
            "sample_frame": sf,
            "frame_index": fr["frame_index"],
            "time": round(float(fr["time"]), 3),
            "file": f"{fr['frame_index']:08d}.jpg",
            "phase_gate": gate,
            "v2": {
                "records": v2_recs,
                "champions": v2_champs,
                "shop": v2_shop,
                "equipment": eq_rows,
                "items": eq_items,
                "recommendations": v2_reco,
            },
            "v3": v3_state,
        })

    shop_comp = {
        "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        "video": results["source"]["source"],
        "total_frames": len(frames),
        "phase_gate_triggered_frames": len(triggered_indices),
        "v2_raw_shop": {
            "slots_evaluated": raw_shop_slots,
            "slots_skipped": 0,
            "geometric_accepted": raw_shop_accepted,
            "geometric_accepted_on_triggered_prep_frames": raw_shop_accepted_on_prep,
            "total_seconds": round(raw_shop_ms_total / 1000.0, 2),
            "avg_ms_per_frame": round(raw_shop_ms_total / len(frames), 2),
        },
        "v3_gated_prefiltered_shop": {
            "slots_evaluated": v3_shop_slots_eval,
            "slots_skipped": v3_shop_slots_skip,
            "slot_skip_ratio": round(v3_shop_slots_skip / raw_shop_slots, 4) if raw_shop_slots else 0.0,
            "geometric_accepted": v3_shop_accepted,
            "prep_retention_vs_raw": round(v3_shop_accepted_on_prep / raw_shop_accepted_on_prep, 4) if raw_shop_accepted_on_prep else 1.0,
            "total_seconds": round(v3_shop_ms_total / 1000.0, 2),
            "time_saved_ratio": round(1.0 - (v3_shop_ms_total / raw_shop_ms_total), 4) if raw_shop_ms_total else 0.0,
        },
        "note": "Geometric accepted count is SIFT+RANSAC pass count, NOT human-verified shop accuracy.",
    }
    (out_dir / "shop_filter_comparison.json").write_text(json.dumps(shop_comp, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle = {
        "schema_version": 3,
        "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        "mode": "offline_s18_archived_full_pipeline_replay",
        "source": results["source"],
        "summary": {
            "samples": len(frames),
            "phase_gate_triggered": len(triggered_indices),
            "phase_gate_skipped": len(frames) - len(triggered_indices),
            "phase_gate_skip_ratio": round((len(frames) - len(triggered_indices)) / len(frames), 4),
            "phase_gate_avg_ms": round(float(np.mean([g["elapsed_ms"] for g in gate_outputs])), 2),
            "v2_total_detections": results["summary"]["detections"],
            "v3_diff_counts_on_triggered_prep": dict(v3_diff_counts),
            "shop_comparison": shop_comp,
            "lineup_count": len(lineups.repo.lineups),
            "accuracy_note": "视频回放仅展示离线检测与推荐联动效果；独立评测口径详见 evaluation_20261214/v3_ablation_video16.json（候选输出率 ≠ 准确率）。",
        },
        "frames": bundle_frames,
    }
    out_bundle = out_dir / "replay_bundle.json"
    out_bundle.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print("OFFLINE_REPLAY_BUNDLE_DONE:", out_bundle)
    print("SHOP_COMPARISON:", json.dumps(shop_comp, ensure_ascii=False, indent=2))
    print("V3_DIFF_COUNTS:", dict(v3_diff_counts))


if __name__ == "__main__":
    main()
