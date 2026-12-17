"""v3 Preparation-Phase Post-Processing & OOV/Non-Piece Rejection Filters.

All thresholds are derived strictly from physical arena geometry and Video 15 (dev set, 47 prep frames).
Zero tuning on Video 16 (held-out blind evaluation).

Modules:
  A. Canonical Alias Normalization (fixes reference library spelling inconsistencies).
  B. Preparation-Phase Non-Piece Filter:
     - Valid own-board + 9-slot bench spatial ROI mask
     - Upper-edge green HP-bar presence verification (green_hp_pixels >= 15)
     - Duplicate/merged box NMS suppression (IoU >= 0.45)
  C. Margin & Multi-View OOV/Ambiguity Rejection Gate:
     - Rejects low-margin / single-view ambiguous guesses (margin < 0.030 and agreeing_views < 2)
  D. Preparation-Phase Static-Slot Multi-Frame Temporal Consensus:
     - Within consecutive preparation frames (dt <= 16s), propagates high-margin names across
       same-slot static boxes (IoU >= 0.55) via margin-weighted consensus voting.
"""
from dataclasses import dataclass, asdict
import copy
import cv2
import numpy as np

CANONICAL_ALIASES = {
    "苍蓝雕纹石像": "苍蓝雕纹魔像",
    "苍蓝魔雕石像": "苍蓝雕纹魔像",
    "绯红树怪": "绯红印记树怪",
}


@dataclass(frozen=True)
class V3FilterConfig:
    # Module A
    use_alias_norm: bool = True
    # Module B: Spatial ROI + Green HP-bar + Duplicate NMS
    use_non_piece_filter: bool = True
    max_box_y2: int = 830
    min_box_y1: int = 120
    min_green_hp_pixels: int = 15
    dedup_iou_threshold: float = 0.45
    # Module C: OOV / Ambiguity Margin + Multi-View Gate (calibrated on Video 15 dev set)
    use_margin_gate: bool = True
    base_candidate_score: float = 0.75
    min_margin: float = 0.030
    min_views_bypass: int = 2
    # Module D: Prep-phase adjacent-frame static-slot consensus
    use_temporal_consensus: bool = True
    temporal_max_dt_seconds: float = 16.5
    temporal_slot_iou: float = 0.55


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = aa + bb - inter
    return inter / denom if denom > 0 else 0.0


def canonical_name(name: str | None) -> str | None:
    if not name or name == "unknown":
        return None
    return CANONICAL_ALIASES.get(name, name)


def in_valid_prep_roi(box: list[float], cfg: V3FilterConfig) -> tuple[bool, str]:
    x1, y1, x2, y2 = box
    if y2 > cfg.max_box_y2:
        return False, "bottom_ui_out_of_bounds"
    if y1 < cfg.min_box_y1:
        return False, "top_hud_out_of_bounds"
    # Right-side arena tent/rabbit decoration zone outside hex grid & bench
    if x1 > 1360 and 490 <= y1 <= 650:
        return False, "right_decoration_zone"
    # Far-left HUD/synergy column
    if x2 < 360:
        return False, "left_synergy_hud_zone"
    return True, "ok"


def green_hp_pixels_above(img_bgr: np.ndarray, box: list[float]) -> int:
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    rx1 = max(0, x1 - 20)
    rx2 = min(w_img, x2 + 20)
    ry1 = max(0, y1 - 72)
    ry2 = min(h_img, y1 + 20)
    if rx2 <= rx1 or ry2 <= ry1:
        return 0
    roi = img_bgr[ry1:ry2, rx1:rx2]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    mask = ((g > 130) & ((g - r) > 28) & ((g - b) > 22)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 2))
    bars = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return int(np.sum(bars))


def dedup_boxes(records: list[dict], iou_thresh: float) -> list[dict]:
    ordered = sorted(records, key=lambda r: float(r.get("detection_confidence") or 0.0), reverse=True)
    kept = []
    for rec in ordered:
        if any(box_iou(rec["xyxy"], k["xyxy"]) >= iou_thresh for k in kept):
            continue
        kept.append(rec)
    return kept


def apply_v3_filters_to_prep_frames(
    prep_frames: list[dict],
    frames_dir,
    cfg: V3FilterConfig,
) -> list[dict]:
    """Apply configured v3 modules to a chronological list of preparation-phase result frames."""
    processed = []
    for fr in prep_frames:
        img_bgr = None
        if cfg.use_non_piece_filter:
            img_path = frames_dir / f"{fr['frame_index']:08d}.jpg"
            img_bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)

        recs = []
        for orig in fr["records"]:
            rec = copy.deepcopy(orig)
            # Module B1 & B2: Spatial ROI + Green HP-bar check
            if cfg.use_non_piece_filter:
                ok_roi, _reason = in_valid_prep_roi(rec["xyxy"], cfg)
                if not ok_roi:
                    continue
                hp_px = green_hp_pixels_above(img_bgr, rec["xyxy"])
                rec["green_hp_pixels"] = hp_px
                if hp_px < cfg.min_green_hp_pixels:
                    continue

            # Module A: Alias normalization
            cand = rec.get("candidate_name")
            if cfg.use_alias_norm:
                cand = canonical_name(cand)
            elif cand == "unknown":
                cand = None

            score = float(rec.get("score") or 0.0)
            margin = float(rec.get("margin") or 0.0)
            views = int(rec.get("agreeing_views") or 0)

            # Base 0.75 candidate check
            is_cand = (score >= cfg.base_candidate_score) and bool(cand)

            # Module C: Margin + Multi-view OOV/ambiguity rejection
            if is_cand and cfg.use_margin_gate:
                if not (margin >= cfg.min_margin or views >= cfg.min_views_bypass):
                    is_cand = False
                    cand = None
                    rec["v3_reject_reason"] = f"low_margin({margin:.4f})_and_views({views})"

            rec["v3_candidate_name"] = cand if is_cand else None
            rec["v3_is_candidate"] = is_cand
            recs.append(rec)

        # Module B3: Duplicate box suppression
        if cfg.use_non_piece_filter:
            recs = dedup_boxes(recs, cfg.dedup_iou_threshold)

        processed.append({
            "frame_index": fr["frame_index"],
            "time": fr["time"],
            "records": recs,
        })

    # Module D: Preparation-phase static-slot temporal consensus (same round, dt <= 16.5s)
    if cfg.use_temporal_consensus and len(processed) > 1:
        # Build slot tracks across adjacent prep frames
        # Use causal + local window within same prep round (consecutive frames with dt <= 16.5s)
        snapshot = copy.deepcopy(processed)
        for i, fr in enumerate(processed):
            t_cur = fr["time"]
            neighbors = [snapshot[j] for j in range(len(snapshot)) if abs(snapshot[j]["time"] - t_cur) <= cfg.temporal_max_dt_seconds]
            for rec in fr["records"]:
                votes = {}
                for nb in neighbors:
                    for nr in nb["records"]:
                        if box_iou(rec["xyxy"], nr["xyxy"]) >= cfg.temporal_slot_iou:
                            nm = nr.get("v3_candidate_name")
                            if nm:
                                w = float(nr.get("score") or 0.0) * (1.0 + 2.0 * float(nr.get("margin") or 0.0))
                                votes[nm] = votes.get(nm, 0.0) + w
                if votes:
                    best_nm, best_w = max(votes.items(), key=lambda kv: kv[1])
                    total_w = sum(votes.values())
                    # Adopt consensus if dominant (>= 60% vote weight)
                    if best_w / total_w >= 0.60:
                        rec["v3_candidate_name"] = best_nm
                        rec["v3_is_candidate"] = True

    return processed
