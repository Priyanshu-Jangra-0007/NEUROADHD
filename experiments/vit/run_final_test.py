"""One-shot final evaluation of frozen ViT-S/16 vs Balanced RF on Peking_2 (N=20) + 95% bootstrap CIs."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data_utils import (
    encode_signed_3ch_padded,
    fit_standardizer,
    load_study1_data,
    transform_standardizer,
)
from models import build_timm_backbone, cosine_warmup_lr, set_head_only

OUT_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]
FROZEN_ARCH = "vit_s16"
FROZEN_TIMM = "vit_small_patch16_224"
FROZEN_HEAD_EPOCHS = 10
FROZEN_FT_EPOCHS = 7
FROZEN_FT_TOTAL_SCHEDULE = 22
FROZEN_VIT_TAU = 0.4250
FROZEN_RF_TAU = 0.4750


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment_batch_3ch(xb: torch.Tensor) -> torch.Tensor:
    b, _, _, _ = xb.shape
    noise = torch.randn((b, 1, 200, 200), device=xb.device, dtype=xb.dtype) * 0.05
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    xb_aug = xb.clone()
    xb_aug[:, 0, 12:212, 12:212] = xb_aug[:, 0, 12:212, 12:212] + noise[:, 0]
    xb_aug[:, 1, 12:212, 12:212] = torch.clamp(xb_aug[:, 0, 12:212, 12:212], min=0.0)
    xb_aug[:, 2, 12:212, 12:212] = torch.clamp(-xb_aug[:, 0, 12:212, 12:212], min=0.0)
    if random.random() < 0.5:
        k = random.randint(2, 6)
        idx = torch.randperm(200, device=xb.device)[:k] + 12
        xb_aug[:, :, idx, :] = 0.0
        xb_aug[:, :, :, idx] = 0.0
    return xb_aug


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> dict:
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def refit_eval_vit(X_dev: np.ndarray, y_dev: np.ndarray, X_test: np.ndarray, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float, int, float]:
    set_seed(seed)
    t0 = time.perf_counter()

    mu, sd = fit_standardizer(X_dev)
    Z_dev = transform_standardizer(X_dev, mu, sd)
    Z_test = transform_standardizer(X_test, mu, sd)

    X_in_dev = torch.from_numpy(encode_signed_3ch_padded(Z_dev))
    X_in_test = torch.from_numpy(encode_signed_3ch_padded(Z_test))

    model = build_timm_backbone(FROZEN_TIMM).to(device)
    n_pos = int(y_dev.sum())
    n_neg = int(len(y_dev) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds_dev = TensorDataset(X_in_dev, torch.from_numpy(y_dev.astype(np.float32)))
    loader = DataLoader(ds_dev, batch_size=16, shuffle=True, drop_last=False)

    # Phase A: head-only
    set_head_only(model, True)
    opt_h = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    for _ in range(FROZEN_HEAD_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_3ch(xb)
            opt_h.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            opt_h.step()

    # Phase B: full fine-tune for frozen epoch count (7 epochs on 22-epoch cosine schedule)
    set_head_only(model, False)
    opt_f = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=5e-2)
    total_steps = FROZEN_FT_TOTAL_SCHEDULE * len(loader)
    warmup_steps = 3 * len(loader)
    step = 0
    for _ in range(FROZEN_FT_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_3ch(xb)
            cosine_warmup_lr(opt_f, 2e-5, step, total_steps, warmup_steps)
            opt_f.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_f.step()
            step += 1

    if device.type == "mps":
        torch.mps.synchronize()
    train_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / (1024 ** 2)

    model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_in_test.to(device)).squeeze(-1)).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_test)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    return probs, train_s, lat_ms, n_params, size_mb


def refit_eval_rf(X_dev: np.ndarray, y_dev: np.ndarray, X_test: np.ndarray, seed: int) -> Tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=1e-6)),
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(f_classif, k=min(1000, X_dev.shape[1]))),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )),
    ])
    pipe.fit(X_dev, y_dev)
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = pipe.predict_proba(X_test)[:, 1]
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_test)
    return probs, train_s, lat_ms


def stratified_bootstrap_ci(y_true: np.ndarray, probs_a: np.ndarray, tau_a: float, probs_b: np.ndarray | None = None, tau_b: float | None = None, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    aucs_a, bals_a, accs_a, sens_a, spec_a = [], [], [], [], []
    d_aucs, d_bals = [], []

    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([bp, bn])
        yt = y_true[b_idx]
        pa = probs_a[b_idx]
        pred_a = (pa >= tau_a).astype(int)
        auc_a = roc_auc_score(yt, pa)
        bal_a = balanced_accuracy_score(yt, pred_a)
        tn, fp, fn, tp = confusion_matrix(yt, pred_a, labels=[0, 1]).ravel()
        aucs_a.append(auc_a)
        bals_a.append(bal_a)
        accs_a.append(accuracy_score(yt, pred_a))
        sens_a.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        spec_a.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

        if probs_b is not None and tau_b is not None:
            pb = probs_b[b_idx]
            pred_b = (pb >= tau_b).astype(int)
            d_aucs.append(auc_a - roc_auc_score(yt, pb))
            d_bals.append(bal_a - balanced_accuracy_score(yt, pred_b))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    out = {
        "roc_auc_ci95": ci95(aucs_a),
        "balanced_accuracy_ci95": ci95(bals_a),
        "accuracy_ci95": ci95(accs_a),
        "sensitivity_ci95": ci95(sens_a),
        "specificity_ci95": ci95(spec_a),
    }
    if d_aucs:
        out["delta_auc_mean"] = float(np.mean(d_aucs))
        out["delta_auc_ci95"] = ci95(d_aucs)
        out["p_auc_gt_0"] = float(np.mean(np.array(d_aucs) > 0))
        out["delta_bal_acc_mean"] = float(np.mean(d_bals))
        out["delta_bal_acc_ci95"] = ci95(d_bals)
        out["p_bal_acc_gt_0"] = float(np.mean(np.array(d_bals) > 0))
    return out


def main():
    dev_df, test_df, roi_cols = load_study1_data()
    X_dev = dev_df[roi_cols].to_numpy(dtype=np.float32)
    y_dev = dev_df["diagnosis"].to_numpy(dtype=int)
    X_test = test_df[roi_cols].to_numpy(dtype=np.float32)
    y_test = test_df["diagnosis"].to_numpy(dtype=int)
    device = get_device()
    print(f"Refitting on {len(X_dev)} dev subjects; evaluating ONCE on Peking_2 (N={len(X_test)}, pos={y_test.sum()}, neg={(1-y_test).sum()}) using device={device}")

    vit_runs, rf_runs = [], []
    vit_probs_all, rf_probs_all = [], []

    for seed in SEEDS:
        vp, v_ts, v_lat, n_params, size_mb = refit_eval_vit(X_dev, y_dev, X_test, seed, device)
        vm = compute_metrics(y_test, vp, FROZEN_VIT_TAU)
        vm.update({"seed": seed, "train_s": v_ts, "lat_ms": v_lat, "params": n_params, "size_mb": round(size_mb, 2)})
        vit_runs.append(vm)
        vit_probs_all.append(vp)
        print(f"[vit_s16     | seed={seed}] Test AUC={vm['roc_auc']:.4f} BalAcc={vm['balanced_accuracy']:.4f} Acc={vm['accuracy']:.4f} Sens={vm['sensitivity']:.4f} Spec={vm['specificity']:.4f} CM={vm['cm']} ({v_ts:.1f}s)")

        rp, r_ts, r_lat = refit_eval_rf(X_dev, y_dev, X_test, seed)
        rm = compute_metrics(y_test, rp, FROZEN_RF_TAU)
        rm.update({"seed": seed, "train_s": r_ts, "lat_ms": r_lat, "params": 0, "size_mb": 1.13})
        rf_runs.append(rm)
        rf_probs_all.append(rp)
        print(f"[balanced_rf | seed={seed}] Test AUC={rm['roc_auc']:.4f} BalAcc={rm['balanced_accuracy']:.4f} Acc={rm['accuracy']:.4f} Sens={rm['sensitivity']:.4f} Spec={rm['specificity']:.4f} CM={rm['cm']} ({r_ts:.2f}s)")

    def agg_runs(runs):
        out = {}
        for k in ["roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1", "train_s", "lat_ms"]:
            vals = [r[k] for r in runs]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        out["params"] = runs[0]["params"]
        out["size_mb"] = runs[0]["size_mb"]
        out["seed_runs"] = runs
        return out

    vit_mean_probs = np.mean(vit_probs_all, axis=0)
    rf_mean_probs = np.mean(rf_probs_all, axis=0)
    test_ens_vit = compute_metrics(y_test, vit_mean_probs, FROZEN_VIT_TAU)
    test_ens_rf = compute_metrics(y_test, rf_mean_probs, FROZEN_RF_TAU)
    test_boot = stratified_bootstrap_ci(y_test, vit_mean_probs, FROZEN_VIT_TAU, rf_mean_probs, FROZEN_RF_TAU)

    # Also compute LOIO (N=133) bootstrap CIs & paired comparison from loio_oof_predictions.json
    oof = json.loads((OUT_DIR / "loio_oof_predictions.json").read_text(encoding="utf-8"))
    loio_res = json.loads((OUT_DIR / "loio_results.json").read_text(encoding="utf-8"))
    loio_boot = {}
    rf_oof_mean = np.mean([oof[f"balanced_rf_seed{s}"]["probs"] for s in SEEDS], axis=0)
    for arch in ["balanced_rf", "roi_token_transformer", "vit_s16", "deit_s"]:
        arch_probs = np.mean([oof[f"{arch}_seed{s}"]["probs"] for s in SEEDS], axis=0)
        tau = loio_res[arch]["median_tau"]
        if arch == "balanced_rf":
            loio_boot[arch] = stratified_bootstrap_ci(y_dev, arch_probs, tau)
        else:
            loio_boot[arch] = stratified_bootstrap_ci(y_dev, arch_probs, tau, rf_oof_mean, loio_res["balanced_rf"]["median_tau"])

    final_out = {
        "frozen_config": {
            "arch": FROZEN_ARCH,
            "timm_name": FROZEN_TIMM,
            "head_epochs": FROZEN_HEAD_EPOCHS,
            "ft_epochs": FROZEN_FT_EPOCHS,
            "ft_total_schedule": FROZEN_FT_TOTAL_SCHEDULE,
            "vit_tau": FROZEN_VIT_TAU,
            "rf_tau": FROZEN_RF_TAU,
            "caveat": "Peking_2 (N=20) was previously used as the final test set for the baseline models; it is not completely untouched for this project.",
        },
        "test_vit_s16": agg_runs(vit_runs),
        "test_balanced_rf": agg_runs(rf_runs),
        "test_ensemble_3seed": {
            "vit_s16": test_ens_vit,
            "balanced_rf": test_ens_rf,
            "bootstrap_ci95_and_paired_vs_rf": test_boot,
        },
        "loio_bootstrap_ci95_and_paired_vs_rf": loio_boot,
    }
    (OUT_DIR / "final_test_results.json").write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    print("\nSaved final_test_results.json")
    print("Test Ensemble ViT-S/16:", test_ens_vit)
    print("Test Ensemble Balanced RF:", test_ens_rf)
    print("Test Paired Bootstrap (ViT-S/16 - Balanced RF):", test_boot)
    print("LOIO Paired Bootstrap (ViT-S/16 - Balanced RF):", loio_boot["vit_s16"])


if __name__ == "__main__":
    main()
