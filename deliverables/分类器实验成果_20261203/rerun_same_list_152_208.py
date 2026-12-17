# -*- coding: utf-8 -*-
r"""
固定同一清单（152/208 全量清单，并附 151/203 剔除 G0061 冲突组对照）重跑四行对照实验：
  1. 扩库前（28 类）· 余弦 1-NN（reviewed_reference_v2 原始门限）
  2. 扩库后（38 类）· 余弦 1-NN（reviewed_reference_v2 原始门限）
  3. 扩库前（28 类）· 融合线性分类器（类别均衡线性 + 余弦门限，在旧校准集按 0 错标定）
  4. 扩库后（38 类）· 融合线性分类器（类别均衡线性 + 余弦门限，在旧校准集按 0 错标定）

运行方式：
    & "D:\Anaconda\envs\pedestrian-tracking\python.exe" deliverables\分类器实验成果_20261203\rerun_same_list_152_208.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.auto_identity.optimize_identity import accepted as ref_accepted
from vision.auto_identity.optimize_identity import reference_scores

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path(__file__).resolve().parent
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
FEAT_DIR = ARTIFACTS_ROOT / "identity_groups_20261117" / "features"
V5_DIR = ARTIFACTS_ROOT / "identity_optimized_20261117_v5"
V2_DIR = ARTIFACTS_ROOT / "identity_capture11_20261130_full_v2"


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def load_cached_embeddings() -> dict:
    emb_map = {}
    for p in FEAT_DIR.glob("*.npz"):
        z = np.load(p, allow_pickle=True)
        for cid, vec in zip(z["ids"], z["embeddings"]):
            emb_map[str(cid)] = vec.astype(np.float32)
    return emb_map


def load_split(name: str, emb_map: dict) -> list:
    items = json.loads((V5_DIR / f"{name}.json").read_text(encoding="utf-8"))
    out = []
    for x in items:
        if x.get("exclusion_reasons"):
            continue
        cid = x["crop_id"]
        if cid in emb_map and x.get("hero_id") and x.get("hero_name"):
            out.append({
                "crop_id": cid,
                "hero_id": str(x["hero_id"]),
                "hero_name": str(x["hero_name"]),
                "source_id": str(x.get("source_sha256") or cid[:20]),
                "vec": emb_map[cid],
            })
    return out


def load_raw_head(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def eval_cosine_1nn(head: dict, items: list, threshold: dict) -> dict:
    X = np.stack([x["vec"] for x in items])
    s = reference_scores(head, X)
    acc = ref_accepted(s, threshold)
    cls_list = [str(c) for c in head["classes"].tolist()]
    names = [str(n) for n in head["names"].tolist()]
    y = np.array([cls_list.index(x["hero_id"]) if x["hero_id"] in cls_list else -1 for x in items], dtype=np.int64)
    in_lib = y >= 0
    named = int(acc.sum())
    correct = int((acc & (s["top"] == y)).sum())
    errors = named - correct
    err_in = int((acc & (s["top"] != y) & in_lib).sum())
    err_out = int((acc & (s["top"] != y) & (~in_lib)).sum())
    error_cases = []
    for i in np.flatnonzero(acc & (s["top"] != y)):
        error_cases.append({
            "crop_id": items[i]["crop_id"],
            "true_hero_id": items[i]["hero_id"],
            "true_hero_name": items[i]["hero_name"],
            "pred_hero_id": cls_list[int(s["top"][i])],
            "pred_hero_name": names[int(s["top"][i])],
            "score": round(float(s["score"][i]), 4),
            "margin": round(float(s["margin"][i]), 4),
            "support": round(float(s["support"][i]), 4),
        })
    n = len(items)
    return {
        "total": n,
        "in_library": int(in_lib.sum()),
        "named": named,
        "correct": correct,
        "errors": errors,
        "errors_in_lib": err_in,
        "errors_out_of_lib": err_out,
        "correct_over_total": round(correct / n, 4),
        "output_rate": round(named / n, 4),
        "precision": round(correct / named, 4) if named > 0 else 1.0,
        "error_cases": error_cases,
    }


def train_balanced_linear(X: np.ndarray, y: np.ndarray, num_classes: int, wd: float = 1e-3):
    cnts = np.bincount(y, minlength=num_classes).astype(np.float32)
    cw = np.where(cnts > 0, len(y) / (num_classes * np.maximum(cnts, 1.0)), 0.0)
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
    w_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)

    model = nn.Linear(X.shape[1], num_classes).to(DEVICE)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(model(X_t), y_t, weight=w_t) + 0.5 * wd * (model.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    model.eval()
    return model


def predict_hybrid_from_weights(W: np.ndarray, b: np.ndarray, head: dict, items: list) -> dict:
    X_te = l2_norm(np.stack([x["vec"] for x in items]))
    classes = [str(c) for c in head["classes"].tolist()]
    names = [str(n) for n in head["names"].tolist()]
    X_ref = l2_norm(head["train_features"].astype(np.float32))
    y_ref = head["train_labels"].astype(np.int64)
    true_ids = [x["hero_id"] for x in items]
    in_lib = np.array([tid in classes for tid in true_ids], dtype=bool)

    logits = X_te @ W.T + b[None, :]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    lin_idx = probs.argmax(axis=1)
    lin_prob = probs.max(axis=1)
    pred_ids = [classes[i] for i in lin_idx]
    pred_names = [names[i] for i in lin_idx]

    sims = X_te @ X_ref.T
    cos_pred_sim = np.zeros(len(items), dtype=np.float32)
    for i in range(len(items)):
        c_mask = (y_ref == lin_idx[i])
        cos_pred_sim[i] = float(sims[i, c_mask].max()) if c_mask.any() else -1.0

    lin_correct = np.array([p == t for p, t in zip(pred_ids, true_ids)], dtype=bool)
    return {
        "in_lib": in_lib,
        "lin_prob": lin_prob,
        "cos_pred_sim": cos_pred_sim,
        "lin_correct": lin_correct,
        "pred_ids": pred_ids,
        "pred_names": pred_names,
    }


def eval_hybrid_gate(res: dict, prob_th: float, cos_th: float) -> dict:
    accept = (res["lin_prob"] >= prob_th) & (res["cos_pred_sim"] >= cos_th)
    named = int(accept.sum())
    correct = int((accept & res["lin_correct"]).sum())
    errors = named - correct
    err_in = int((accept & (~res["lin_correct"]) & res["in_lib"]).sum())
    err_out = int((accept & (~res["lin_correct"]) & (~res["in_lib"])).sum())
    n = len(res["lin_correct"])
    return {
        "total": n,
        "in_library": int(res["in_lib"].sum()),
        "named": named,
        "correct": correct,
        "errors": errors,
        "errors_in_lib": err_in,
        "errors_out_of_lib": err_out,
        "correct_over_total": round(correct / n, 4),
        "output_rate": round(named / n, 4),
        "precision": round(correct / named, 4) if named > 0 else 1.0,
    }


def calibrate_and_eval_hybrid(W: np.ndarray, b: np.ndarray, head: dict, cal_items: list, ev_items: list, fixed_th=None):
    cal_r = predict_hybrid_from_weights(W, b, head, cal_items)
    ev_r = predict_hybrid_from_weights(W, b, head, ev_items)
    if fixed_th is not None:
        pth, cth = fixed_th
        mc = eval_hybrid_gate(cal_r, pth, cth)
        me = eval_hybrid_gate(ev_r, pth, cth)
        return {"softmax_prob": round(float(pth), 3), "cosine_sim": round(float(cth), 3)}, mc, me

    best = None
    for pth in np.linspace(0.50, 0.95, 46):
        for cth in np.linspace(0.80, 0.92, 25):
            mc = eval_hybrid_gate(cal_r, float(pth), float(cth))
            if mc["errors"] == 0:
                key = (mc["correct"], float(cth), float(pth))
                if best is None or key > best[0]:
                    best = (key, float(pth), float(cth), mc, eval_hybrid_gate(ev_r, float(pth), float(cth)))
    _, pth, cth, mc, me = best
    return {"softmax_prob": round(pth, 3), "cosine_sim": round(cth, 3)}, mc, me


def main():
    emb_map = load_cached_embeddings()
    cal_152 = load_split("calibration", emb_map)
    ev_208 = load_split("evaluation", emb_map)
    blocked = set(json.loads((V5_DIR / "data_diff.json").read_text(encoding="utf-8"))["blocked_crop_ids"])
    cal_151 = [x for x in cal_152 if x["crop_id"] not in blocked]
    ev_203 = [x for x in ev_208 if x["crop_id"] not in blocked]

    head_v5 = load_raw_head(V5_DIR / "identity_head.npz")
    head_v2 = load_raw_head(V2_DIR / "identity_head.npz")
    th_1nn = json.loads((V5_DIR / "model_config.json").read_text(encoding="utf-8"))["threshold"]

    # Train v5 linear classifier (same protocol as run_classifier_experiment.py)
    mod_v5 = train_balanced_linear(
        l2_norm(head_v5["train_features"].astype(np.float32)),
        head_v5["train_labels"].astype(np.int64),
        len(head_v5["classes"]),
        wd=1e-3,
    )
    W_v5 = mod_v5.weight.detach().cpu().numpy().astype(np.float32)
    b_v5 = mod_v5.bias.detach().cpu().numpy().astype(np.float32)

    # Load exported frozen v2 38-class linear classifier weights (.npz) directly
    npz_v2 = np.load(OUT_DIR / "linear_classifier_full_v2_38cls.npz", allow_pickle=False)
    W_v2 = npz_v2["weight"].astype(np.float32)
    b_v2 = npz_v2["bias"].astype(np.float32)
    th_v2_exported = (float(npz_v2["prob_threshold"]), float(npz_v2["cosine_threshold"]))

    # Also verify freshly trained v2 matches exported weights
    mod_v2_fresh = train_balanced_linear(
        l2_norm(head_v2["train_features"].astype(np.float32)),
        head_v2["train_labels"].astype(np.int64),
        len(head_v2["classes"]),
        wd=1e-3,
    )
    max_w_diff = float(np.max(np.abs(mod_v2_fresh.weight.detach().cpu().numpy() - W_v2)))

    def build_table(cal_items, ev_items, tag):
        r1_c = eval_cosine_1nn(head_v5, cal_items, th_1nn)
        r1_e = eval_cosine_1nn(head_v5, ev_items, th_1nn)
        r2_c = eval_cosine_1nn(head_v2, cal_items, th_1nn)
        r2_e = eval_cosine_1nn(head_v2, ev_items, th_1nn)

        th_v5_hyb, r3_c, r3_e = calibrate_and_eval_hybrid(W_v5, b_v5, head_v5, cal_items, ev_items)
        th_v2_hyb, r4_c, r4_e = calibrate_and_eval_hybrid(W_v2, b_v2, head_v2, cal_items, ev_items, fixed_th=th_v2_exported)

        rows = [
            {
                "row": "1_before_28cls_cosine_1nn",
                "label": "扩库前 · 余弦 1-NN（28类）",
                "threshold": th_1nn,
                "calibration": r1_c,
                "evaluation": r1_e,
                "combined_total": r1_c["total"] + r1_e["total"],
                "combined_correct": r1_c["correct"] + r1_e["correct"],
                "combined_errors": r1_c["errors"] + r1_e["errors"],
            },
            {
                "row": "2_after_38cls_cosine_1nn",
                "label": "扩库后 · 余弦 1-NN（38类）",
                "threshold": th_1nn,
                "calibration": r2_c,
                "evaluation": r2_e,
                "combined_total": r2_c["total"] + r2_e["total"],
                "combined_correct": r2_c["correct"] + r2_e["correct"],
                "combined_errors": r2_c["errors"] + r2_e["errors"],
            },
            {
                "row": "3_before_28cls_hybrid_linear",
                "label": "扩库前 · 融合线性分类器（28类）",
                "threshold": th_v5_hyb,
                "calibration": r3_c,
                "evaluation": r3_e,
                "combined_total": r3_c["total"] + r3_e["total"],
                "combined_correct": r3_c["correct"] + r3_e["correct"],
                "combined_errors": r3_c["errors"] + r3_e["errors"],
            },
            {
                "row": "4_after_38cls_hybrid_linear",
                "label": "扩库后 · 融合线性分类器（38类）",
                "threshold": th_v2_hyb,
                "calibration": r4_c,
                "evaluation": r4_e,
                "combined_total": r4_c["total"] + r4_e["total"],
                "combined_correct": r4_c["correct"] + r4_e["correct"],
                "combined_errors": r4_c["errors"] + r4_e["errors"],
            },
        ]
        # Same-list deltas (strictly within identical sample manifest)
        deltas = {
            "after_38cls_hybrid_vs_after_38cls_1nn": {
                "calibration_correct_diff": r4_c["correct"] - r2_c["correct"],
                "evaluation_correct_diff": r4_e["correct"] - r2_e["correct"],
                "combined_correct_diff": (r4_c["correct"] + r4_e["correct"]) - (r2_c["correct"] + r2_e["correct"]),
                "combined_errors_diff": (r4_c["errors"] + r4_e["errors"]) - (r2_c["errors"] + r2_e["errors"]),
            },
            "after_38cls_hybrid_vs_before_28cls_hybrid": {
                "calibration_correct_diff": r4_c["correct"] - r3_c["correct"],
                "evaluation_correct_diff": r4_e["correct"] - r3_e["correct"],
                "combined_correct_diff": (r4_c["correct"] + r4_e["correct"]) - (r3_c["correct"] + r3_e["correct"]),
            },
            "after_38cls_hybrid_vs_before_28cls_1nn": {
                "calibration_correct_diff": r4_c["correct"] - r1_c["correct"],
                "evaluation_correct_diff": r4_e["correct"] - r1_e["correct"],
                "combined_correct_diff": (r4_c["correct"] + r4_e["correct"]) - (r1_c["correct"] + r1_e["correct"]),
                "combined_errors_diff": (r4_c["errors"] + r4_e["errors"]) - (r1_c["errors"] + r1_e["errors"]),
            },
        }
        return {"manifest_tag": tag, "calibration_size": len(cal_items), "evaluation_size": len(ev_items), "rows": rows, "same_list_deltas": deltas}

    result = {
        "note": "同清单严格四行对照；152/208 含 G0061 冲突组 6 条塔里克样本（校准 1 条、开发 5 条），151/203 为剔除 G0061 后清单。门限均在旧校准集标定，旧开发集为已观察开发集回归，非独立新对局盲测准确率。",
        "exported_v2_weight_repro_max_abs_diff": round(max_w_diff, 6),
        "g0061_diff_samples": {
            "calibration_only_in_152": [{"crop_id": x["crop_id"], "hero_name": x["hero_name"]} for x in cal_152 if x["crop_id"] in blocked],
            "evaluation_only_in_208": [{"crop_id": x["crop_id"], "hero_name": x["hero_name"]} for x in ev_208 if x["crop_id"] in blocked],
        },
        "same_list_152_208": build_table(cal_152, ev_208, "fixed_152_208_full"),
        "same_list_151_203_no_g0061": build_table(cal_151, ev_203, "fixed_151_203_excluding_g0061"),
    }

    out_path = OUT_DIR / "same_list_comparison_152_208.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Saved:", out_path)
    for key in ("same_list_152_208", "same_list_151_203_no_g0061"):
        tbl = result[key]
        print(f"\n--- {key} (cal={tbl['calibration_size']}, ev={tbl['evaluation_size']}) ---")
        for r in tbl["rows"]:
            c, e = r["calibration"], r["evaluation"]
            tot = r["combined_total"]
            cc = r["combined_correct"]
            ce = r["combined_errors"]
            print(
                f"  {r['label']:28s} | "
                f"cal: {c['correct']:3d}/{c['total']} ({c['correct']/c['total']*100:5.2f}%, err={c['errors']}) | "
                f"ev: {e['correct']:3d}/{e['total']} ({e['correct']/e['total']*100:5.2f}%, err={e['errors']}) | "
                f"sum: {cc:3d}/{tot} ({cc/tot*100:5.2f}%), 误报 {ce}/{tot}"
            )
            if e.get("error_cases"):
                print("     ev error_cases:", e["error_cases"])
        print("  same_list_deltas:", json.dumps(tbl["same_list_deltas"], ensure_ascii=False))


if __name__ == "__main__":
    main()
