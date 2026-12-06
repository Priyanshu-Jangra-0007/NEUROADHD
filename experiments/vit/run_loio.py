"""7-Fold Leave-One-Site-Out (LOIO) CV across 3 seeds on the 133 dev subjects."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from torch.utils.data import DataLoader, TensorDataset

from data_utils import (
    encode_signed_3ch_padded,
    fit_standardizer,
    load_study1_data,
    transform_standardizer,
    vec_to_symmetric_matrix,
)
from models import ROITokenTransformer, build_timm_backbone, cosine_warmup_lr, set_head_only

OUT_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]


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


def get_device_for_arch(arch: str) -> torch.device:
    # Swin-T's shifted-window roll / relative-position-bias ops hang on Apple MPS.
    if arch == "swin_t":
        return torch.device("cpu")
    return get_device()


def best_threshold_bal_acc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_score = 0.50, -1.0
    for t in np.linspace(0.25, 0.75, 21):
        score = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, tau: float = 0.50) -> dict:
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "n": int(len(y_true)),
        "roc_auc": auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def augment_batch_3ch(xb: torch.Tensor) -> torch.Tensor:
    """Mild symmetric edge noise + random ROI row/col dropout on 200x200 interior."""
    if not xb.requires_grad and xb.ndim == 4:
        noise = torch.randn_like(xb[:, :, 12:212, 12:212]) * 0.05
        noise = 0.5 * (noise + noise.transpose(-1, -2))
        xb = xb.clone()
        xb[:, 0, 12:212, 12:212] = xb[:, 0, 12:212, 12:212] + noise[:, 0]
        xb[:, 1, 12:212, 12:212] = torch.clamp(xb[:, 0, 12:212, 12:212], min=0.0)
        xb[:, 2, 12:212, 12:212] = torch.clamp(-xb[:, 0, 12:212, 12:212], min=0.0)
        # Random ROI dropout (zero out 8% of ROIs symmetrically)
        mask = (torch.rand((xb.size(0), 1, 200), device=xb.device) > 0.08).float()
        mat_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)  # (B, 1, 200, 200)
        xb[:, :, 12:212, 12:212] = xb[:, :, 12:212, 12:212] * mat_mask
    return xb


def augment_batch_tokens(xb: torch.Tensor) -> torch.Tensor:
    """Symmetric noise + ROI dropout for (B, 200, 200) token matrices."""
    noise = torch.randn_like(xb) * 0.06
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    mask = (torch.rand((xb.size(0), 200), device=xb.device) > 0.12).float()
    xb_aug = (xb + noise) * (mask.unsqueeze(-1) * mask.unsqueeze(-2))
    return xb_aug


def train_eval_rf_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> Tuple[np.ndarray, float, float, int, float]:
    t0 = time.perf_counter()
    # Choose threshold via inner 3-fold stratified CV strictly inside X_tr
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_inner = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in skf.split(X_tr, y_tr):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(0.0)),
            ("scaler", StandardScaler()),
            ("select", SelectKBest(f_classif, k=100)),
            ("rf", RandomForestClassifier(n_estimators=50, max_depth=3, max_features="sqrt", class_weight="balanced", random_state=seed)),
        ])
        pipe.fit(X_tr[itr], y_tr[itr])
        oof_inner[iva] = pipe.predict_proba(X_tr[iva])[:, 1]
    tau = best_threshold_bal_acc(y_tr, oof_inner)

    full_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=100)),
        ("rf", RandomForestClassifier(n_estimators=50, max_depth=3, max_features="sqrt", class_weight="balanced", random_state=seed)),
    ])
    full_pipe.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = full_pipe.predict_proba(X_te)[:, 1]
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_te)
    return probs, tau, train_s, 0, lat_ms


def train_eval_torch_fold(
    arch: str,
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw: np.ndarray,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, float, int, float, int, float, float]:
    set_seed(seed)
    t0 = time.perf_counter()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=seed)
    itr, iva = next(sss.split(X_tr_raw, y_tr))

    mean, std = fit_standardizer(X_tr_raw[itr])
    Z_itr = transform_standardizer(X_tr_raw[itr], mean, std)
    Z_iva = transform_standardizer(X_tr_raw[iva], mean, std)
    Z_te = transform_standardizer(X_te_raw, mean, std)

    is_token = arch == "roi_token_transformer"
    if is_token:
        X_in_tr = torch.from_numpy(vec_to_symmetric_matrix(Z_itr))
        X_in_va = torch.from_numpy(vec_to_symmetric_matrix(Z_iva))
        X_in_te = torch.from_numpy(vec_to_symmetric_matrix(Z_te))
        model = ROITokenTransformer().to(device)
    else:
        timm_map = {
            "vit_s16": "vit_small_patch16_224",
            "swin_t": "swin_tiny_patch4_window7_224",
            "deit_s": "deit_small_patch16_224",
        }
        X_in_tr = torch.from_numpy(encode_signed_3ch_padded(Z_itr))
        X_in_va = torch.from_numpy(encode_signed_3ch_padded(Z_iva))
        X_in_te = torch.from_numpy(encode_signed_3ch_padded(Z_te))
        model = build_timm_backbone(timm_map[arch]).to(device)

    n_pos = max(1, int(y_tr[itr].sum()))
    n_neg = max(1, int(len(itr) - n_pos))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    ds_tr = TensorDataset(X_in_tr, torch.from_numpy(y_tr[itr].astype(np.float32)))
    loader_tr = DataLoader(ds_tr, batch_size=16, shuffle=True, drop_last=False)

    best_score = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())

    if is_token:
        total_epochs = 32
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-2)
        total_steps = total_epochs * len(loader_tr)
        warmup_steps = 4 * len(loader_tr)
        step = 0
        for ep in range(1, total_epochs + 1):
            model.train()
            for xb, yb in loader_tr:
                xb, yb = xb.to(device), yb.to(device)
                xb = augment_batch_tokens(xb)
                cosine_warmup_lr(opt, 8e-4, step, total_steps, warmup_steps)
                opt.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1

            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_in_va.to(device))).cpu().numpy()
            auc = roc_auc_score(y_tr[iva], vp) if len(np.unique(y_tr[iva])) == 2 else 0.5
            if auc > best_score:
                best_score = auc
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())
    else:
        # Phase A: head-only (10 epochs)
        set_head_only(model, True)
        head_params = [p for p in model.parameters() if p.requires_grad]
        opt_h = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-2)
        for _ in range(10):
            model.train()
            for xb, yb in loader_tr:
                xb, yb = xb.to(device), yb.to(device)
                xb = augment_batch_3ch(xb)
                opt_h.zero_grad()
                loss = criterion(model(xb).squeeze(-1), yb)
                loss.backward()
                opt_h.step()

        # Phase B: full fine-tune with low LR + warmup + cosine + early stopping (max 22 epochs)
        set_head_only(model, False)
        ft_epochs = 22
        opt_f = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=5e-2)
        total_steps = ft_epochs * len(loader_tr)
        warmup_steps = 3 * len(loader_tr)
        step = 0
        patience, no_imp = 8, 0
        for ep in range(1, ft_epochs + 1):
            model.train()
            for xb, yb in loader_tr:
                xb, yb = xb.to(device), yb.to(device)
                xb = augment_batch_3ch(xb)
                cosine_warmup_lr(opt_f, 2e-5, step, total_steps, warmup_steps)
                opt_f.zero_grad()
                loss = criterion(model(xb).squeeze(-1), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_f.step()
                step += 1

            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_in_va.to(device)).squeeze(-1)).cpu().numpy()
            auc = roc_auc_score(y_tr[iva], vp) if len(np.unique(y_tr[iva])) == 2 else 0.5
            if auc > best_score:
                best_score = auc
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_probs = torch.sigmoid(model(X_in_va.to(device)).squeeze(-1)).cpu().numpy()
    tau = best_threshold_bal_acc(y_tr[iva], va_probs)

    train_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / (1024 ** 2)

    # Inference latency on held-out site
    t1 = time.perf_counter()
    with torch.no_grad():
        te_probs = torch.sigmoid(model(X_in_te.to(device)).squeeze(-1)).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_te_raw)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    return te_probs, tau, best_epoch, train_s, n_params, size_mb, lat_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Benchmark 1 fold of ViT models to estimate runtime.")
    parser.add_argument("--smoke-archs", nargs="+", default=["roi_token_transformer", "vit_s16", "swin_t", "deit_s"])
    parser.add_argument("--archs", nargs="+", default=["balanced_rf", "roi_token_transformer", "vit_s16", "swin_t", "deit_s"])
    args = parser.parse_args()

    dev_df, _, roi_cols = load_study1_data()
    X_all = dev_df[roi_cols].to_numpy(dtype=np.float32)
    y_all = dev_df["diagnosis"].to_numpy(dtype=int)
    sites_all = dev_df["site"].to_numpy()
    unique_sites = sorted(np.unique(sites_all).tolist())
    device = get_device()
    print(f"Using default device={device}, subjects={len(dev_df)}, sites={unique_sites}")

    if args.smoke:
        s0 = unique_sites[0]
        tr_idx = np.where(sites_all != s0)[0]
        te_idx = np.where(sites_all == s0)[0]
        for arch in args.smoke_archs:
            arch_dev = get_device_for_arch(arch)
            probs, tau, ep, ts, np_cnt, smb, lms = train_eval_torch_fold(arch, X_all[tr_idx], y_all[tr_idx], X_all[te_idx], 42, arch_dev)
            print(f"SMOKE {arch:22s} ({arch_dev.type}): fold={s0} | time={ts:.2f}s | ep={ep} | tau={tau} | params={np_cnt:,} | size={smb:.1f} MB | lat={lms:.2f} ms/subj")
        return

    summary = {}
    oof_store = {}

    for arch in args.archs:
        seed_runs = []
        for seed in SEEDS:
            oof_probs = np.zeros(len(y_all), dtype=np.float64)
            oof_preds = np.zeros(len(y_all), dtype=int)
            fold_taus, fold_epochs, fold_times, fold_lats = [], [], [], []
            per_site = {}
            n_params, size_mb = 0, 0.0

            for site in unique_sites:
                tr_idx = np.where(sites_all != site)[0]
                te_idx = np.where(sites_all == site)[0]
                if arch == "balanced_rf":
                    probs, tau, ts, ep, lms = train_eval_rf_fold(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], seed)
                    n_params, size_mb = 0, 1.13
                else:
                    arch_dev = get_device_for_arch(arch)
                    probs, tau, ep, ts, n_params, size_mb, lms = train_eval_torch_fold(arch, X_all[tr_idx], y_all[tr_idx], X_all[te_idx], seed, arch_dev)

                oof_probs[te_idx] = probs
                oof_preds[te_idx] = (probs >= tau).astype(int)
                fold_taus.append(tau)
                fold_epochs.append(ep)
                fold_times.append(ts)
                fold_lats.append(lms)
                per_site[site] = compute_metrics(y_all[te_idx], probs, tau=tau)

            # Pooled metrics across all 133 OOF predictions
            tn, fp, fn, tp = confusion_matrix(y_all, oof_preds, labels=[0, 1]).ravel()
            pooled = {
                "roc_auc": float(roc_auc_score(y_all, oof_probs)),
                "balanced_accuracy": float(balanced_accuracy_score(y_all, oof_preds)),
                "accuracy": float(accuracy_score(y_all, oof_preds)),
                "sensitivity": float(recall_score(y_all, oof_preds, zero_division=0)),
                "specificity": float(tn / (tn + fp)),
                "precision": float(precision_score(y_all, oof_preds, zero_division=0)),
                "f1": float(f1_score(y_all, oof_preds, zero_division=0)),
                "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "median_tau": float(np.median(fold_taus)),
                "median_epoch": int(np.median(fold_epochs)),
                "total_train_s": float(np.sum(fold_times)),
                "mean_lat_ms": float(np.mean(fold_lats)),
                "params": int(n_params),
                "size_mb": round(size_mb, 2),
                "per_site": per_site,
            }
            seed_runs.append(pooled)
            oof_store[f"{arch}_seed{seed}"] = {"probs": oof_probs.tolist(), "preds": oof_preds.tolist()}
            print(f"[{arch:22s} | seed={seed}] Pooled AUC={pooled['roc_auc']:.4f} BalAcc={pooled['balanced_accuracy']:.4f} Sens={pooled['sensitivity']:.4f} Spec={pooled['specificity']:.4f} Time={pooled['total_train_s']:.1f}s")

        # Aggregate mean +/- std across 3 seeds
        agg = {}
        for k in ["roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1", "total_train_s", "mean_lat_ms"]:
            vals = [r[k] for r in seed_runs]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        agg["median_tau"] = float(np.median([r["median_tau"] for r in seed_runs]))
        agg["median_epoch"] = int(np.median([r["median_epoch"] for r in seed_runs]))
        agg["params"] = seed_runs[0]["params"]
        agg["size_mb"] = seed_runs[0]["size_mb"]
        agg["seed_runs"] = seed_runs
        summary[arch] = agg

    (OUT_DIR / "loio_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "loio_oof_predictions.json").write_text(json.dumps(oof_store), encoding="utf-8")
    print("\nSaved loio_results.json and loio_oof_predictions.json")


if __name__ == "__main__":
    main()
