# -*- coding: utf-8 -*-
r"""
金铲铲棋子身份识别：冻结 1280 维特征 + 类别均衡轻量线性分类器对照实验脚本

功能：
1. 实验一：样本量 >= 20 的 20 个头部英雄，按截图来源 source_id 严格 5 折分组交叉验证，
   对比余弦 1-NN、余弦类中心、类别均衡线性分类器与轻量 MLP。
2. 实验二：全量 28 类（扩库前 v5）与 38 类（扩库后 full_v2），在包含库外未见英雄的完整
   旧校准集（152 条）与旧开发集（208 条）上进行开集对比，并与 PPT 第 7 页原数据对照。
3. 导出轻量线性分类器模型权重（.npz 纯 NumPy 格式与 .pt PyTorch 格式）、汇总指标 JSON
   与逐样本预测明细 CSV。

运行方式（需带 PyTorch 环境）：
    & "D:\Anaconda\envs\pedestrian-tracking\python.exe" run_classifier_experiment.py
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(r"D:\创新实践课程\jcc-recommendation-system")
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
    items = json.load(open(V5_DIR / f"{name}.json", encoding="utf-8"))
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


def load_identity_head(path: Path):
    z = np.load(path, allow_pickle=True)
    return {
        "classes": [str(c) for c in z["classes"]],
        "names": [str(n) for n in z["names"]],
        "features": l2_norm(z["train_features"].astype(np.float32)),
        "labels": z["train_labels"].astype(np.int64),
        "source_ids": [str(s) for s in z["train_source_ids"]],
        "crop_ids": [str(c) for c in z["train_crop_ids"]],
        "variants": [str(v) for v in z["train_variants"]],
    }


def train_balanced_linear(X: np.ndarray, y: np.ndarray, num_classes: int, wd: float = 1e-3, balanced: bool = True):
    cnts = np.bincount(y, minlength=num_classes).astype(np.float32)
    cw = np.where(cnts > 0, len(y) / (num_classes * np.maximum(cnts, 1.0)), 0.0)
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
    w_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE) if balanced else None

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


def train_mlp(X: np.ndarray, y: np.ndarray, num_classes: int, hidden: int = 128, wd: float = 5e-2, epochs: int = 250):
    X_t = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    y_t = torch.tensor(y, dtype=torch.long, device=DEVICE)
    model = nn.Sequential(
        nn.Linear(X.shape[1], hidden),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(hidden, num_classes),
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(X_t), y_t)
        loss.backward()
        opt.step()
    model.eval()
    return model


def cosine_1nn_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray):
    sims = X_te @ X_tr.T
    N = X_te.shape[0]
    preds = np.zeros(N, dtype=np.int64)
    top1 = np.zeros(N, dtype=np.float32)
    margins = np.zeros(N, dtype=np.float32)
    uniq = np.unique(y_tr)
    for i in range(N):
        row = sims[i]
        best_c, best_s, second_s = -1, -2.0, -2.0
        for c in uniq:
            s = float(row[y_tr == c].max())
            if s > best_s:
                second_s = best_s
                best_s = s
                best_c = c
            elif s > second_s:
                second_s = s
        preds[i] = best_c
        top1[i] = best_s
        margins[i] = best_s - second_s
    return preds, top1, margins


def cosine_centroid_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, num_classes: int):
    cents = np.zeros((num_classes, X_tr.shape[1]), dtype=np.float32)
    valid = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        m = y_tr == c
        if m.any():
            v = X_tr[m].mean(axis=0)
            cents[c] = v / max(float(np.linalg.norm(v)), 1e-8)
            valid[c] = True
    sims = X_te @ cents.T
    sims[:, ~valid] = -2.0
    preds = sims.argmax(axis=1)
    top1 = sims.max(axis=1)
    return preds, top1


def cov_at_prec(preds: np.ndarray, y_true: np.ndarray, conf: np.ndarray, target_p: float = 1.0) -> int:
    order = np.argsort(-conf)
    corr = (preds == y_true)
    best, cum = 0, 0
    for k, idx in enumerate(order, start=1):
        cum += int(corr[idx])
        if cum / k >= target_p:
            best = k
    return best


def predict_open_set(model, head: dict, items: list):
    X_te = l2_norm(np.stack([x["vec"] for x in items]))
    classes = head["classes"]
    names = head["names"]
    X_ref = head["features"]
    y_ref = head["labels"]
    true_ids = [x["hero_id"] for x in items]
    in_lib = np.array([tid in classes for tid in true_ids], dtype=bool)

    with torch.no_grad():
        logits = model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE))
        probs = F.softmax(logits, dim=-1).cpu().numpy()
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


def eval_gate(res: dict, prob_th: float, cos_th: float) -> dict:
    accept = (res["lin_prob"] >= prob_th) & (res["cos_pred_sim"] >= cos_th)
    named = int(accept.sum())
    correct = int((accept & res["lin_correct"]).sum())
    errors = named - correct
    err_in = int((accept & (~res["lin_correct"]) & res["in_lib"]).sum())
    err_out = int((accept & (~res["lin_correct"]) & (~res["in_lib"])).sum())
    N = len(res["lin_correct"])
    return {
        "total": N,
        "in_library": int(res["in_lib"].sum()),
        "named": named,
        "correct": correct,
        "errors": errors,
        "errors_in_lib": err_in,
        "errors_out_of_lib": err_out,
        "output_rate": round(named / N, 4),
        "precision": round(correct / named, 4) if named > 0 else 1.0,
    }


def save_open_set_csv(path: Path, items: list, res: dict, prob_th: float, cos_th: float):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "crop_id", "true_hero_id", "true_hero_name", "in_library",
            "pred_hero_id", "pred_hero_name", "softmax_prob", "cosine_pred_sim",
            "accepted", "output_name", "is_correct"
        ])
        for i, item in enumerate(items):
            acc = bool((res["lin_prob"][i] >= prob_th) and (res["cos_pred_sim"][i] >= cos_th))
            out_name = res["pred_names"][i] if acc else "unknown"
            is_corr = bool(acc and res["lin_correct"][i])
            w.writerow([
                item["crop_id"], item["hero_id"], item["hero_name"], bool(res["in_lib"][i]),
                res["pred_ids"][i], res["pred_names"][i],
                f"{res['lin_prob'][i]:.4f}", f"{res['cos_pred_sim'][i]:.4f}",
                acc, out_name, is_corr
            ])


def main():
    print(f"Device: {DEVICE}")
    emb_map = load_cached_embeddings()
    tr_v5 = load_split("train", emb_map)
    cal_v5 = load_split("calibration", emb_map)
    ev_v5 = load_split("evaluation", emb_map)
    head_v5 = load_identity_head(V5_DIR / "identity_head.npz")
    head_v2 = load_identity_head(V2_DIR / "identity_head.npz")

    # Capture11 new original samples
    v5_cids = {x["crop_id"] for x in tr_v5 + cal_v5 + ev_v5}
    cap11_orig = []
    for feat, lbl, sid, cid, var in zip(
        head_v2["features"], head_v2["labels"], head_v2["source_ids"], head_v2["crop_ids"], head_v2["variants"]
    ):
        if var == "original" and cid not in v5_cids:
            cap11_orig.append({
                "crop_id": cid,
                "hero_id": head_v2["classes"][lbl],
                "hero_name": head_v2["names"][lbl],
                "source_id": sid,
                "vec": feat,
            })

    # ------------------------------------------------------------------
    # Experiment 1: Top-20 High-Sample Heroes (>=20), 5-Fold Group CV
    # ------------------------------------------------------------------
    all_samples = tr_v5 + cal_v5 + ev_v5 + cap11_orig
    hero_counts = Counter(x["hero_name"] for x in all_samples)
    top_heroes = sorted([h for h, c in hero_counts.items() if c >= 20], key=lambda h: -hero_counts[h])
    sub = [x for x in all_samples if x["hero_name"] in top_heroes]
    h2i = {h: i for i, h in enumerate(top_heroes)}
    X_all = l2_norm(np.stack([x["vec"] for x in sub]))
    y_all = np.array([h2i[x["hero_name"]] for x in sub], dtype=np.int64)
    sids_all = np.array([x["source_id"] for x in sub])

    K, C = 5, len(top_heroes)
    src_to_idxs = defaultdict(list)
    for idx, sid in enumerate(sids_all):
        src_to_idxs[sid].append(idx)
    fold_of_idx = np.zeros(len(sub), dtype=np.int64)
    fold_cls_cnt = np.zeros((K, C), dtype=np.int64)
    fold_tot_cnt = np.zeros(K, dtype=np.int64)
    for sid, idxs in sorted(src_to_idxs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        cls_list = [y_all[i] for i in idxs]
        scores = [sum(fold_cls_cnt[f, c] for c in cls_list) * 1000 + fold_tot_cnt[f] for f in range(K)]
        bf = int(np.argmin(scores))
        for i in idxs:
            fold_of_idx[i] = bf
            fold_cls_cnt[bf, y_all[i]] += 1
            fold_tot_cnt[bf] += 1

    oof_1nn_p, oof_1nn_s, oof_1nn_m = np.zeros(len(sub), int), np.zeros(len(sub)), np.zeros(len(sub))
    oof_cen_p, oof_cen_s = np.zeros(len(sub), int), np.zeros(len(sub))
    oof_lin_p, oof_lin_prob = np.zeros(len(sub), int), np.zeros(len(sub))
    oof_mlp_p, oof_mlp_prob = np.zeros(len(sub), int), np.zeros(len(sub))

    for f in range(K):
        va = fold_of_idx == f
        tr = ~va
        oof_1nn_p[va], oof_1nn_s[va], oof_1nn_m[va] = cosine_1nn_predict(X_all[tr], y_all[tr], X_all[va])
        oof_cen_p[va], oof_cen_s[va] = cosine_centroid_predict(X_all[tr], y_all[tr], X_all[va], C)
        lin_m = train_balanced_linear(X_all[tr], y_all[tr], C, wd=1e-3, balanced=True)
        with torch.no_grad():
            pr = F.softmax(lin_m(torch.tensor(X_all[va], dtype=torch.float32, device=DEVICE)), dim=-1).cpu().numpy()
            oof_lin_p[va], oof_lin_prob[va] = pr.argmax(axis=1), pr.max(axis=1)
        mlp_m = train_mlp(X_all[tr], y_all[tr], C)
        with torch.no_grad():
            pm = F.softmax(mlp_m(torch.tensor(X_all[va], dtype=torch.float32, device=DEVICE)), dim=-1).cpu().numpy()
            oof_mlp_p[va], oof_mlp_prob[va] = pm.argmax(axis=1), pm.max(axis=1)

    # Save per-hero CV CSV
    with open(OUT_DIR / "high_sample_20heroes_cv.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["hero_name", "sample_count", "cosine_1nn_acc", "balanced_linear_acc", "mlp_acc"])
        for i, h in enumerate(top_heroes):
            m = y_all == i
            w.writerow([
                h, int(m.sum()),
                f"{(oof_1nn_p[m] == i).mean():.4f}",
                f"{(oof_lin_p[m] == i).mean():.4f}",
                f"{(oof_mlp_p[m] == i).mean():.4f}",
            ])

    strict_1nn = (oof_1nn_s >= 0.85) & (oof_1nn_m >= 0.10)
    exp1_summary = {
        "num_heroes": C,
        "total_samples": len(sub),
        "distinct_sources": len(src_to_idxs),
        "cosine_1nn": {
            "top1_acc": round(float((oof_1nn_p == y_all).mean()), 4),
            "cov_at_100p": cov_at_prec(oof_1nn_p, y_all, oof_1nn_s, 1.0),
            "strict_named": int(strict_1nn.sum()),
            "strict_correct": int((oof_1nn_p[strict_1nn] == y_all[strict_1nn]).sum()),
        },
        "cosine_centroid": {
            "top1_acc": round(float((oof_cen_p == y_all).mean()), 4),
            "cov_at_100p": cov_at_prec(oof_cen_p, y_all, oof_cen_s, 1.0),
        },
        "balanced_linear_wd1e3": {
            "top1_acc": round(float((oof_lin_p == y_all).mean()), 4),
            "cov_at_100p": cov_at_prec(oof_lin_p, y_all, oof_lin_prob, 1.0),
        },
        "lightweight_mlp": {
            "top1_acc": round(float((oof_mlp_p == y_all).mean()), 4),
            "cov_at_100p": cov_at_prec(oof_mlp_p, y_all, oof_mlp_prob, 1.0),
        },
    }

    # ------------------------------------------------------------------
    # Experiment 2: Full Open-Set Comparison (v5 28-cls & full_v2 38-cls)
    # ------------------------------------------------------------------
    exp2_summary = {}
    for tag, head in [("v5_before_28cls", head_v5), ("full_v2_after_38cls", head_v2)]:
        mod = train_balanced_linear(head["features"], head["labels"], len(head["classes"]), wd=1e-3, balanced=True)
        cal_r = predict_open_set(mod, head, cal_v5)
        ev_r = predict_open_set(mod, head, ev_v5)

        # Calibrate hybrid gate on cal_v5 for 0 errors
        best_hyb = None
        for pth in np.linspace(0.50, 0.95, 46):
            for cth in np.linspace(0.80, 0.92, 25):
                mc = eval_gate(cal_r, float(pth), float(cth))
                if mc["errors"] == 0:
                    key = (mc["correct"], float(cth), float(pth))
                    if best_hyb is None or key > best_hyb[0]:
                        best_hyb = (key, float(pth), float(cth), mc, eval_gate(ev_r, float(pth), float(cth)))

        _, pth, cth, mc, me = best_hyb
        exp2_summary[tag] = {
            "num_classes": len(head["classes"]),
            "train_vectors": int(len(head["features"])),
            "calibrated_thresholds": {"softmax_prob": round(pth, 3), "cosine_sim": round(cth, 3)},
            "old_calibration": mc,
            "old_evaluation": me,
            "combined_correct": mc["correct"] + me["correct"],
            "combined_errors": mc["errors"] + me["errors"],
        }

        if tag == "full_v2_after_38cls":
            # Save trained lightweight classifier weights (.npz & .pt)
            W = mod.weight.detach().cpu().numpy().astype(np.float32)
            b = mod.bias.detach().cpu().numpy().astype(np.float32)
            np.savez(
                OUT_DIR / "linear_classifier_full_v2_38cls.npz",
                weight=W,
                bias=b,
                classes=np.array(head["classes"]),
                names=np.array(head["names"]),
                prob_threshold=np.array(pth, dtype=np.float32),
                cosine_threshold=np.array(cth, dtype=np.float32),
                l2_weight_decay=np.array(1e-3, dtype=np.float32),
            )
            torch.save(
                {
                    "state_dict": mod.state_dict(),
                    "classes": head["classes"],
                    "names": head["names"],
                    "prob_threshold": pth,
                    "cosine_threshold": cth,
                },
                OUT_DIR / "linear_classifier_full_v2_38cls.pt",
            )
            save_open_set_csv(OUT_DIR / "open_set_predictions_cal.csv", cal_v5, cal_r, pth, cth)
            save_open_set_csv(OUT_DIR / "open_set_predictions_eval.csv", ev_v5, ev_r, pth, cth)

    # Load PPT Slide 7 baseline from old_data_regression.json
    ppt_baseline = json.load(open(V2_DIR / "old_data_regression.json", encoding="utf-8"))

    summary = {
        "experiment_1_high_sample_20heroes_5fold_cv": exp1_summary,
        "experiment_2_full_open_set_hybrid_classifier": exp2_summary,
        "ppt_slide7_cosine_1nn_baseline": ppt_baseline,
    }
    with open(OUT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Saved all outputs to:", OUT_DIR)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
