"""Lightweight, interpretable Preparation Phase Gate (Phase Detector) for Golden Spatula / TFT.

Core Physical Principle:
- During the Preparation Phase, the game engine renders the translucent population helmet
  watermark (🪖 X/X) at the upper-center of the arena floor (x:785..895, y:150..250) while
  the upper enemy half of the board remains empty (low Canny edge density, zero enemy red HP bars).
- During Combat, Carousel, Transitions, Black Screens, and Full-Screen Augment Selection,
  the helmet watermark disappears and/or upper-arena clutter, gold carousel icon, or dark/augment
  occlusion signals immediately fire.

Calibration & Evaluation Protocol:
- Helmet gradient template (`vision/phase_templates/helmet_watermark_v15.png`) and all thresholds
  are derived STRICTLY from Video 15 (140 frames, dev set).
- Evaluated strictly BLIND (zero tuning) on Video 16 (113 frames).
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import time
import cv2
import numpy as np

TEMPLATE_PATH = Path(__file__).resolve().parent / "phase_templates" / "helmet_watermark_v15.png"


@dataclass(frozen=True)
class PhaseGateConfig:
    # 1. Exclude black & dark transitions
    min_board_brightness: float = 75.0
    # 2. Exclude carousel (4th HUD icon turns bright gold)
    max_carousel_gear_gold: float = 0.05
    # 3. Exclude full-screen augment selection cards
    max_augment_green: float = 0.05
    # 4. Exclude cluttered combat / UI overlays on upper-center arena
    max_upper_center_edges: float = 0.055
    # 5. Primary signal: Helmet watermark gradient-NCC (strong trigger)
    strong_helmet_ncc: float = 0.65
    # 6. Secondary signal (for partial tooltip/hex-grid overlap during prep):
    #    moderate helmet match + very quiet upper-center arena + no enemy red HP bars
    soft_helmet_ncc: float = 0.35
    soft_max_upper_edges: float = 0.032
    soft_max_upper_red_hp: int = 80


DEFAULT_CONFIG = PhaseGateConfig()
_CACHED_HELMET_GRAD = None


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _get_helmet_grad() -> np.ndarray:
    global _CACHED_HELMET_GRAD
    if _CACHED_HELMET_GRAD is None:
        raw = np.fromfile(str(TEMPLATE_PATH), dtype=np.uint8)
        tmpl = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if tmpl is None:
            raise FileNotFoundError(f"Missing helmet template: {TEMPLATE_PATH}")
        _CACHED_HELMET_GRAD = _grad_mag(tmpl)
    return _CACHED_HELMET_GRAD


def extract_phase_signals(img_bgr: np.ndarray) -> dict:
    if img_bgr.shape[1] != 1920 or img_bgr.shape[0] != 1080:
        img_bgr = cv2.resize(img_bgr, (1920, 1080), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Board center brightness
    board_v = float(np.mean(hsv[220:760, 420:1480, 2]))

    # 2. Carousel gold gear icon
    gear = hsv[10:55, 925:975]
    gear_gold = float(np.mean(
        (gear[:, :, 0] >= 15) & (gear[:, :, 0] <= 32)
        & (gear[:, :, 1] >= 120) & (gear[:, :, 2] >= 150)
    ))

    # 3. Augment card occlusion emerald/gold headers
    aug = hsv[190:350, 500:1420]
    aug_green = float(np.mean(
        (aug[:, :, 0] >= 35) & (aug[:, :, 0] <= 75)
        & (aug[:, :, 1] >= 80) & (aug[:, :, 2] >= 75)
    ))

    # 4. Upper-center enemy-half Canny edge density
    uc_edges = float(np.mean(cv2.Canny(gray[110:270, 680:1240], 80, 180) > 0))

    # 5. Helmet watermark gradient-NCC (search region around x:770..910, y:135..265)
    s_grad = _grad_mag(gray[135:265, 770:910])
    helmet_ncc = float(cv2.matchTemplate(s_grad, _get_helmet_grad(), cv2.TM_CCOEFF_NORMED).max())

    # 6. Enemy red/orange horizontal HP bars strictly inside upper enemy half (y:78..250, x:540..1320)
    u_b = img_bgr[78:250, 540:1320, 0].astype(np.int16)
    u_g = img_bgr[78:250, 540:1320, 1].astype(np.int16)
    u_r = img_bgr[78:250, 540:1320, 2].astype(np.int16)
    u_red = ((u_r > 175) & ((u_r - u_g) > 65) & ((u_r - u_b) > 65)).astype(np.uint8)
    k_hp = cv2.getStructuringElement(cv2.MORPH_RECT, (14, 3))
    upper_red_hp_px = int(np.sum(cv2.morphologyEx(u_red, cv2.MORPH_OPEN, k_hp)))

    return {
        "board_v": round(board_v, 2),
        "gear_gold": round(gear_gold, 4),
        "aug_green": round(aug_green, 4),
        "uc_edges": round(uc_edges, 4),
        "helmet_ncc": round(helmet_ncc, 4),
        "upper_red_hp_px": upper_red_hp_px,
    }


def classify_frame(img_bgr: np.ndarray, cfg: PhaseGateConfig = DEFAULT_CONFIG) -> dict:
    t0 = time.perf_counter()
    sig = extract_phase_signals(img_bgr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if sig["board_v"] < cfg.min_board_brightness:
        state, is_prep, reason = "dark_or_black", False, f"board_v={sig['board_v']}<{cfg.min_board_brightness}"
    elif sig["gear_gold"] > cfg.max_carousel_gear_gold:
        state, is_prep, reason = "carousel", False, f"gear_gold={sig['gear_gold']}>{cfg.max_carousel_gear_gold}"
    elif sig["aug_green"] > cfg.max_augment_green:
        state, is_prep, reason = "ui_occlusion", False, f"aug_green={sig['aug_green']}>{cfg.max_augment_green}"
    elif sig["uc_edges"] > cfg.max_upper_center_edges:
        state, is_prep, reason = "combat_or_cluttered", False, f"uc_edges={sig['uc_edges']}>{cfg.max_upper_center_edges}"
    elif sig["helmet_ncc"] >= cfg.strong_helmet_ncc:
        state, is_prep, reason = "preparation", True, f"strong_helmet_ncc={sig['helmet_ncc']}"
    elif (
        sig["helmet_ncc"] >= cfg.soft_helmet_ncc
        and sig["uc_edges"] <= cfg.soft_max_upper_edges
        and sig["upper_red_hp_px"] <= cfg.soft_max_upper_red_hp
    ):
        state, is_prep, reason = "preparation", True, f"soft_helmet_ncc={sig['helmet_ncc']}_quiet_arena"
    else:
        state, is_prep, reason = "combat_or_transition", False, f"helmet_ncc={sig['helmet_ncc']}<{cfg.strong_helmet_ncc}"

    return {
        "is_preparation": is_prep,
        "predicted_state": state,
        "reason": reason,
        "elapsed_ms": round(elapsed_ms, 2),
        "signals": sig,
    }


def evaluate_frames(frame_items: list[tuple[int, str, str]], cfg: PhaseGateConfig = DEFAULT_CONFIG) -> dict:
    tp = fp = fn = tn = 0
    fps_list, fns_list = [], []
    times = []
    for sf, path, gt_scene in frame_items:
        im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        out = classify_frame(im, cfg)
        times.append(out["elapsed_ms"])
        gt_prep = (gt_scene == "preparation")
        pred_prep = out["is_preparation"]
        if gt_prep and pred_prep:
            tp += 1
        elif not gt_prep and pred_prep:
            fp += 1
            fps_list.append({"sample_frame": sf, "gt_scene": gt_scene, "reason": out["reason"], "signals": out["signals"]})
        elif gt_prep and not pred_prep:
            fn += 1
            fns_list.append({"sample_frame": sf, "gt_scene": gt_scene, "reason": out["reason"], "signals": out["signals"]})
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    non_prep_total = fp + tn
    skipped_ratio = (tn + fn) / len(frame_items) if frame_items else 0.0
    return {
        "config": asdict(cfg),
        "total_frames": len(frame_items),
        "gt_preparation": tp + fn,
        "gt_non_preparation": non_prep_total,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "non_prep_rejection_rate": round(tn / non_prep_total, 4) if non_prep_total else 0.0,
        "frames_skipped_compute_saved_ratio": round(skipped_ratio, 4),
        "avg_ms_per_frame": round(float(np.mean(times)), 2) if times else 0.0,
        "false_positives": fps_list,
        "false_negatives": fns_list,
    }
