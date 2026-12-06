"""Exploratory Study 2 (Athena N=564) LOIO comparison: Balanced RF vs ViT-S/16.

Isolated in experiments/vit/study2/. Does not modify any existing files or merge with Study 1.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

VIT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VIT_ROOT))
from models import build_timm_backbone, cosine_warmup_lr, set_head_only  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = VIT_ROOT.parent.parent / "NeuroADHD" / "data" / "athena"
SEEDS = [42, 100, 2026]
N_ROIS = 190
PAD = (224 - N_ROIS) // 2  # 17 px per side -> 17 + 190 + 17 = 224
TRIU_I, TRIU_J = np.triu_indices(N_ROIS, k=1)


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


def load_study2_primary564() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and verify the 564 primary-QC Athena subjects (368 dev + 196 NYU)."""
    cache_path = DATA_ROOT / "features" / "exploratory_label_free_cache.npz"
    pheno_path = DATA_ROOT / "phenotypes" / "adhd200_preprocessed_phenotypics.tsv"
    roi_meta_path = DATA_ROOT / "features" / "dev_valid_roi_set.json"

    z = np.load(cache_path, allow_pickle=True)
    mask = z["exclude_primary_050"] == 0
    sids = z["subject_ids"][mask]
    insts = z["institutions"][mask]
    X = z["pearson_z_edges"][mask].astype(np.float32)
    ts = z["timeseries_obj"][mask]
    meta = json.loads(str(z["meta_json"]))
    roi_meta = json.loads(roi_meta_path.read_text(encoding="utf-8"))

    # Verification checks (stop if anything doesn't match)
    assert len(sids) == 564, f"Expected 564 subjects, got {len(sids)}"
    assert int((insts != "NYU").sum()) == 368, "Expected 368 dev subjects"
    assert int((insts == "NYU").sum()) == 196, "Expected 196 NYU subjects"
    sids_norm = [str(s).strip().lstrip("0") or "0" for s in sids]
    assert len(set(sids_norm)) == 564, "Duplicate subject IDs detected!"
    assert X.shape == (564, 17955) and np.isfinite(X).all(), f"Bad X shape/finiteness: {X.shape}"
    assert set(t.shape[1] for t in ts) == {190}, "Unexpected ROI count in timeseries"
    assert meta["roi_names"] == roi_meta["kept_roi_names"], "ROI order mismatch!"
    assert set(np.unique(insts)) == {"KKI", "NYU", "NeuroIMAGE", "OHSU", "Peking"}

    dx_map: Dict[str, int] = {}
    with open(pheno_path, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = str(row.get("ScanDir ID", "")).strip().lstrip("0") or "0"
            dx = str(row.get("DX", "")).strip()
            if dx == "0":
                dx_map[sid] = 0
            elif dx in {"1", "2", "3"}:
                dx_map[sid] = 1
    y = np.array([dx_map[s] for s in sids_norm], dtype=int)
    assert int((y == 0).sum()) == 321 and int((y == 1).sum()) == 243, "Unexpected class counts!"
    return X, y, insts, np.array(sids_norm)


def fit_standardizer(X_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def encode_190_to_224_3ch(Z_vec: np.ndarray) -> np.ndarray:
    """Reconstruct 190x190 symmetric matrix, 3 signed channels, zero-pad 17px -> 224x224."""
    n = Z_vec.shape[0]
    mats = np.zeros((n, N_ROIS, N_ROIS), dtype=np.float32)
    mats[:, TRIU_I, TRIU_J] = Z_vec
    mats[:, TRIU_J, TRIU_I] = Z_vec
    ch0 = mats
    ch1 = np.maximum(mats, 0.0)
    ch2 = np.maximum(-mats, 0.0)
    stacked = np.stack([ch0, ch1, ch2], axis=1)  # (N, 3, 190, 190)
    return np.pad(stacked, ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD)), mode="constant", constant_values=0.0)


def augment_batch_3ch(xb: torch.Tensor) -> torch.Tensor:
    b = xb.shape[0]
    noise = torch.randn((b, 1, N_ROIS, N_ROIS), device=xb.device, dtype=xb.dtype) * 0.05
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    xb_aug = xb.clone()
    sl = slice(PAD, PAD + N_ROIS)
    xb_aug[:, 0, sl, sl] = xb_aug[:, 0, sl, sl] + noise[:, 0]
    xb_aug[:, 1, sl, sl] = torch.clamp(xb_aug[:, 0, sl, sl], min=0.0)
    xb_aug[:, 2, sl, sl] = torch.clamp(-xb_aug[:, 0, sl, sl], min=0.0)
    if random.random() < 0.5:
        k = random.randint(2, 6)
        idx = torch.randperm(N_ROIS, device=xb.device)[:k] + PAD
        xb_aug[:, :, idx, :] = 0.0
        xb_aug[:, :, :, idx] = 0.0
    return xb_aug


def best_threshold_bal_acc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_score = 0.50, -1.0
    for t in np.linspace(0.25, 0.75, 21):
        score = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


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


def train_eval_rf_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> Tuple[np.ndarray, float, float, float]:
    t0 = time.perf_counter()

    def make_pipe():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(threshold=1e-6)),
            ("scaler", StandardScaler()),
            ("sel", SelectKBest(f_classif, k=min(1000, X_tr.shape[1]))),
            ("clf", RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            )),
        ])

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_p = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in skf.split(X_tr, y_tr):
        p = make_pipe()
        p.fit(X_tr[itr], y_tr[itr])
        oof_p[iva] = p.predict_proba(X_tr[iva])[:, 1]
    tau = best_threshold_bal_acc(y_tr, oof_p)

    full_pipe = make_pipe()
    full_pipe.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    te_probs = full_pipe.predict_proba(X_te)[:, 1]
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_te)
    return te_probs, tau, train_s, lat_ms


def train_eval_vit_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int, device: torch.device) -> Tuple[np.ndarray, float, int, float, int, float, float]:
    set_seed(seed)
    t0 = time.perf_counter()

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    itr, iva = next(sss.split(X_tr, y_tr))

    mu, sd = fit_standardizer(X_tr[itr])
    Z_itr = (X_tr[itr] - mu) / sd
    Z_iva = (X_tr[iva] - mu) / sd
    Z_te = (X_te - mu) / sd

    X_in_tr = torch.from_numpy(encode_190_to_224_3ch(Z_itr))
    X_in_va = torch.from_numpy(encode_190_to_224_3ch(Z_iva))
    X_in_te = torch.from_numpy(encode_190_to_224_3ch(Z_te))

    model = build_timm_backbone("vit_small_patch16_224").to(device)
    n_pos = int(y_tr[itr].sum())
    n_neg = int(len(itr) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader_tr = DataLoader(TensorDataset(X_in_tr, torch.from_numpy(y_tr[itr].astype(np.float32))), batch_size=16, shuffle=True)

    # Phase A: head-only (10 epochs)
    set_head_only(model, True)
    opt_h = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    for _ in range(10):
        model.train()
        for xb, yb in loader_tr:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_3ch(xb)
            opt_h.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            opt_h.step()

    # Phase B: full fine-tune (max 22 epochs, patience 8 on inner val ROC-AUC)
    set_head_only(model, False)
    ft_epochs = 22
    opt_f = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=5e-2)
    total_steps = ft_epochs * len(loader_tr)
    warmup_steps = 3 * len(loader_tr)
    step = 0
    best_score, best_epoch, best_state = -1.0, 1, copy.deepcopy(model.state_dict())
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
        auc = roc_auc_score(y_tr[iva], vp)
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

    if device.type == "mps":
        torch.mps.synchronize()
    train_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.state_dict().values()) / (1024 ** 2)

    t1 = time.perf_counter()
    with torch.no_grad():
        te_probs = torch.sigmoid(model(X_in_te.to(device)).squeeze(-1)).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    lat_ms = (time.perf_counter() - t1) * 1000.0 / len(X_te)

    del model
    if device.type == "mps":
        torch.mps.empty_cache()

    return te_probs, tau, best_epoch, train_s, n_params, size_mb, lat_ms


def stratified_bootstrap_summary(y_true: np.ndarray, oof_store: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    # Per-seed mean paired comparison AND 3-seed ensemble comparison
    vit_aucs_ens, rf_aucs_ens, d_aucs_ens, d_bals_ens = [], [], [], []
    vit_aucs_sm, rf_aucs_sm, d_aucs_sm, d_bals_sm = [], [], [], []

    vit_ens_p = np.mean([oof_store[f"vit_s16_seed{s}"]["probs"] for s in SEEDS], axis=0)
    rf_ens_p = np.mean([oof_store[f"balanced_rf_seed{s}"]["probs"] for s in SEEDS], axis=0)
    vit_ens_pred = (vit_ens_p >= oof_store["vit_median_tau"]).astype(int)
    rf_ens_pred = (rf_ens_p >= oof_store["rf_median_tau"]).astype(int)

    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]

        # Ensemble
        va_e = roc_auc_score(yt, vit_ens_p[b_idx])
        ra_e = roc_auc_score(yt, rf_ens_p[b_idx])
        vit_aucs_ens.append(va_e)
        rf_aucs_ens.append(ra_e)
        d_aucs_ens.append(va_e - ra_e)
        d_bals_ens.append(balanced_accuracy_score(yt, vit_ens_pred[b_idx]) - balanced_accuracy_score(yt, rf_ens_pred[b_idx]))

        # Per-seed mean (using each seed's fold-tuned predictions & probs)
        va_s, ra_s, da_s, db_s = [], [], [], []
        for s in SEEDS:
            vp = np.array(oof_store[f"vit_s16_seed{s}"]["probs"])[b_idx]
            rp = np.array(oof_store[f"balanced_rf_seed{s}"]["probs"])[b_idx]
            vpr = np.array(oof_store[f"vit_s16_seed{s}"]["preds"])[b_idx]
            rpr = np.array(oof_store[f"balanced_rf_seed{s}"]["preds"])[b_idx]
            va = roc_auc_score(yt, vp)
            ra = roc_auc_score(yt, rp)
            va_s.append(va)
            ra_s.append(ra)
            da_s.append(va - ra)
            db_s.append(balanced_accuracy_score(yt, vpr) - balanced_accuracy_score(yt, rpr))
        vit_aucs_sm.append(np.mean(va_s))
        rf_aucs_sm.append(np.mean(ra_s))
        d_aucs_sm.append(np.mean(da_s))
        d_bals_sm.append(np.mean(db_s))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "per_seed_mean": {
            "vit_roc_auc_ci95": ci95(vit_aucs_sm),
            "vit_frac_auc_gt_050": float(np.mean(np.array(vit_aucs_sm) > 0.5)),
            "rf_roc_auc_ci95": ci95(rf_aucs_sm),
            "rf_frac_auc_gt_050": float(np.mean(np.array(rf_aucs_sm) > 0.5)),
            "delta_auc_mean": float(np.mean(d_aucs_sm)),
            "delta_auc_ci95": ci95(d_aucs_sm),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_aucs_sm) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_bals_sm)),
            "delta_bal_acc_ci95": ci95(d_bals_sm),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_bals_sm) > 0)),
        },
        "ensemble_3seed": {
            "vit_roc_auc": float(roc_auc_score(y_true, vit_ens_p)),
            "vit_roc_auc_ci95": ci95(vit_aucs_ens),
            "vit_frac_auc_gt_050": float(np.mean(np.array(vit_aucs_ens) > 0.5)),
            "rf_roc_auc": float(roc_auc_score(y_true, rf_ens_p)),
            "rf_roc_auc_ci95": ci95(rf_aucs_ens),
            "rf_frac_auc_gt_050": float(np.mean(np.array(rf_aucs_ens) > 0.5)),
            "delta_auc_mean": float(np.mean(d_aucs_ens)),
            "delta_auc_ci95": ci95(d_aucs_ens),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_aucs_ens) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_bals_ens)),
            "delta_bal_acc_ci95": ci95(d_bals_ens),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_bals_ens) > 0)),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1 fold (KKI) to estimate 15-fold runtime.")
    args = parser.parse_args()

    X_all, y_all, sites_all, _ = load_study2_primary564()
    unique_sites = sorted(np.unique(sites_all).tolist())
    device = get_device()
    maj_acc = float(max((y_all == 0).mean(), (y_all == 1).mean()))
    print(f"Verified Study 2 Primary: N={len(y_all)} (TDC={(y_all==0).sum()}, ADHD={(y_all==1).sum()}, maj_acc={maj_acc:.4f}), sites={unique_sites}, device={device}")

    if args.smoke:
        s0 = unique_sites[0]
        tr_idx = np.where(sites_all != s0)[0]
        te_idx = np.where(sites_all == s0)[0]
        _, r_tau, r_ts, r_lat = train_eval_rf_fold(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], 42)
        print(f"SMOKE balanced_rf ({s0}): time={r_ts:.2f}s | tau={r_tau} | lat={r_lat:.2f} ms/subj")
        _, v_tau, v_ep, v_ts, v_np, v_mb, v_lat = train_eval_vit_fold(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], 42, device)
        print(f"SMOKE vit_s16     ({s0}): time={v_ts:.2f}s | ep={v_ep} | tau={v_tau} | params={v_np:,} | size={v_mb:.1f} MB | lat={v_lat:.2f} ms/subj")
        est_total_min = 15 * (r_ts + v_ts) / 60.0
        print(f"ESTIMATED FULL 15-FOLD RUNTIME (5 sites x 3 seeds): ~{est_total_min:.1f} min")
        return

    summary = {"majority_class_accuracy": maj_acc, "n_total": int(len(y_all)), "n_tdc": int((y_all == 0).sum()), "n_adhd": int((y_all == 1).sum())}
    oof_store: dict = {}

    for arch in ["balanced_rf", "vit_s16"]:
        seed_runs = []
        all_fold_taus = []
        for seed in SEEDS:
            oof_probs = np.zeros(len(y_all), dtype=np.float64)
            oof_preds = np.zeros(len(y_all), dtype=int)
            fold_taus, fold_epochs, fold_times, fold_lats = [], [], [], []
            per_site = {}
            n_params, size_mb = 0, 1.13

            for site in unique_sites:
                tr_idx = np.where(sites_all != site)[0]
                te_idx = np.where(sites_all == site)[0]
                if arch == "balanced_rf":
                    probs, tau, ts, lms = train_eval_rf_fold(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], seed)
                    ep = 0
                else:
                    probs, tau, ep, ts, n_params, size_mb, lms = train_eval_vit_fold(X_all[tr_idx], y_all[tr_idx], X_all[te_idx], seed, device)

                oof_probs[te_idx] = probs
                oof_preds[te_idx] = (probs >= tau).astype(int)
                fold_taus.append(tau)
                all_fold_taus.append(tau)
                fold_epochs.append(ep)
                fold_times.append(ts)
                fold_lats.append(lms)
                per_site[site] = compute_metrics(y_all[te_idx], probs, tau=tau)

            pooled = compute_metrics(y_all, oof_probs, tau=0.5)
            # Recompute thresholded metrics using per-fold oof_preds
            tn, fp, fn, tp = confusion_matrix(y_all, oof_preds, labels=[0, 1]).ravel()
            pooled.update({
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
            })
            seed_runs.append(pooled)
            oof_store[f"{arch}_seed{seed}"] = {"probs": oof_probs.tolist(), "preds": oof_preds.tolist()}
            print(f"[{arch:12s} | seed={seed}] Pooled AUC={pooled['roc_auc']:.4f} BalAcc={pooled['balanced_accuracy']:.4f} Acc={pooled['accuracy']:.4f} Sens={pooled['sensitivity']:.4f} Spec={pooled['specificity']:.4f} F1={pooled['f1']:.4f} Time={pooled['total_train_s']:.1f}s")

        agg = {}
        for k in ["roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1", "total_train_s", "mean_lat_ms"]:
            vals = [r[k] for r in seed_runs]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        agg["median_tau"] = float(np.median(all_fold_taus))
        agg["median_epoch"] = int(np.median([r["median_epoch"] for r in seed_runs]))
        agg["params"] = seed_runs[0]["params"]
        agg["size_mb"] = seed_runs[0]["size_mb"]
        agg["seed_runs"] = seed_runs
        summary[arch] = agg
        oof_store["vit_median_tau" if arch == "vit_s16" else "rf_median_tau"] = agg["median_tau"]

    summary["bootstrap_95ci"] = stratified_bootstrap_summary(y_all, oof_store)
    (OUT_DIR / "study2_vit_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "study2_vit_oof.json").write_text(json.dumps(oof_store), encoding="utf-8")
    print("\nSaved study2_vit_results.json and study2_vit_oof.json")
    print("Bootstrap 95% CIs:", json.dumps(summary["bootstrap_95ci"], indent=2))


if __name__ == "__main__":
    main()
