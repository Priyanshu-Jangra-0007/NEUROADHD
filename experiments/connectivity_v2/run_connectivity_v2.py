"""Exploratory Connectivity v2: Fisher-z vs Tangent Space vs ComBat vs Regularized Linear Models.

Isolated in experiments/connectivity_v2/ on branch exp/connectivity-v2.
Does not modify any existing code, data, or results.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]

# Fixed search grids (declared before running)
GRID_K = [100, 500, 1000]
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_L1_RATIO = [0.2, 0.5, 0.8]


# ---------------------------------------------------------------------------
# 1. Data Loaders (Study 1 N=133 excl Peking_2; Study 2 N=564)
# ---------------------------------------------------------------------------

def load_study1_dev() -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Load Study 1 (N=133, excluding Peking_2): Fisher-z edges, ROI time series (T, 200), y, sites."""
    feat_path = ROOT / "NeuroADHD/data/adhd200/features/cc200/cc200_connectivity_features.csv"
    df = pd.read_csv(feat_path)
    dev = df[df["site"] != "Peking_2"].reset_index(drop=True)
    roi_cols = [c for c in dev.columns if c.startswith("ROI_")]
    assert len(roi_cols) == 19900, f"Expected 19900 ROI cols, got {len(roi_cols)}"
    X_fz = dev[roi_cols].to_numpy(dtype=np.float64)
    y = dev["diagnosis"].to_numpy(dtype=int)
    sites = dev["site"].to_numpy()

    cc200_dir = ROOT / "NeuroADHD/data/adhd200/raw/cc200"
    ts_list: List[np.ndarray] = []
    for sid in dev["subject_id"]:
        p = cc200_dir / f"{int(sid):07d}_session_1" / "roi_CC200.csv"
        arr = pd.read_csv(p, index_col=0).to_numpy(dtype=np.float64).T  # (T, 200)
        assert arr.shape[1] == 200 and np.isfinite(arr).all()
        ts_list.append(arr)
    return X_fz, ts_list, y, sites


def load_study2_564() -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Load Study 2 (N=564 primary-QC): Fisher-z edges, ROI time series (T, 190), y, sites."""
    cache_path = ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz"
    pheno_path = ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv"
    z = np.load(cache_path, allow_pickle=True)
    mask = z["exclude_primary_050"] == 0
    sids = z["subject_ids"][mask]
    sites = z["institutions"][mask]
    X_fz = z["pearson_z_edges"][mask].astype(np.float64)
    ts_list = [np.asarray(t, dtype=np.float64) for t in z["timeseries_obj"][mask]]

    dx_map: Dict[str, int] = {}
    with open(pheno_path, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = str(row.get("ScanDir ID", "")).strip().lstrip("0") or "0"
            dx = str(row.get("DX", "")).strip()
            if dx == "0":
                dx_map[sid] = 0
            elif dx in {"1", "2", "3"}:
                dx_map[sid] = 1
    y = np.array([dx_map[str(s).strip().lstrip("0") or "0"] for s in sids], dtype=int)
    assert len(y) == 564 and X_fz.shape == (564, 17955)
    return X_fz, ts_list, y, sites


# ---------------------------------------------------------------------------
# 2. Ledoit-Wolf Covariance & Riemannian Tangent Space
# ---------------------------------------------------------------------------

def compute_ledoit_wolf_covs(ts_list: List[np.ndarray]) -> np.ndarray:
    """Compute (N, P, P) SPD correlation-scale Ledoit-Wolf matrices per subject."""
    covs = []
    for ts in ts_list:
        # Standardize each ROI time series to zero mean, unit variance
        mu = ts.mean(axis=0, keepdims=True)
        sd = ts.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        ts_std = (ts - mu) / sd
        c = LedoitWolf(assume_centered=True).fit(ts_std).covariance_
        c = 0.5 * (c + c.T)
        covs.append(c)
    return np.stack(covs, axis=0)


def _sym_mat_pow(M: np.ndarray, power: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    vals = np.maximum(vals, 1e-10)
    return (vecs * (vals ** power)) @ vecs.T


def _sym_mat_log(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    vals = np.maximum(vals, 1e-10)
    return (vecs * np.log(vals)) @ vecs.T


def _sym_mat_exp(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(M)
    return (vecs * np.exp(vals)) @ vecs.T


def fit_frechet_mean(covs_tr: np.ndarray, n_iter: int = 5) -> np.ndarray:
    """Fit Riemannian Fréchet geometric mean strictly on training covariances."""
    # Initialize with log-Euclidean mean
    log_sum = np.zeros_like(covs_tr[0])
    for C in covs_tr:
        log_sum += _sym_mat_log(C)
    G = _sym_mat_exp(log_sum / len(covs_tr))
    for _ in range(n_iter):
        G_inv_half = _sym_mat_pow(G, -0.5)
        G_half = _sym_mat_pow(G, 0.5)
        tang_sum = np.zeros_like(G)
        for C in covs_tr:
            tang_sum += _sym_mat_log(G_inv_half @ C @ G_inv_half)
        step = tang_sum / len(covs_tr)
        G = G_half @ _sym_mat_exp(step) @ G_half
        G = 0.5 * (G + G.T)
        if np.linalg.norm(step, ord="fro") < 1e-5:
            break
    return G


def project_tangent(covs: np.ndarray, G_ref: np.ndarray) -> np.ndarray:
    """Project (N, P, P) SPD matrices to tangent space at G_ref -> (N, P*(P+1)//2)."""
    p = covs.shape[1]
    triu_i, triu_j = np.triu_indices(p, k=0)
    off_diag = triu_i != triu_j
    scale = np.where(off_diag, np.sqrt(2.0), 1.0)
    G_inv_half = _sym_mat_pow(G_ref, -0.5)
    out = np.empty((len(covs), len(triu_i)), dtype=np.float64)
    for idx, C in enumerate(covs):
        T = _sym_mat_log(G_inv_half @ C @ G_inv_half)
        out[idx] = T[triu_i, triu_j] * scale
    return out


# ---------------------------------------------------------------------------
# 3. Empirical-Bayes ComBat (Label-Free, Fit on Training Sites Only)
# ---------------------------------------------------------------------------

def fit_combat_params(X_tr: np.ndarray, sites_tr: np.ndarray) -> dict:
    """Fit intercept-only (label-free) empirical-Bayes ComBat on training sites."""
    unique_sites = sorted(np.unique(sites_tr).tolist())
    n_samples, n_feat = X_tr.shape
    alpha = X_tr.mean(axis=0)  # grand mean (1 x F)

    # Pooled residual variance after removing site means
    resid = np.empty_like(X_tr)
    gamma_hat = {}
    delta_hat = {}
    site_n = {}
    for s in unique_sites:
        m = sites_tr == s
        site_n[s] = int(m.sum())
        gamma_hat[s] = X_tr[m].mean(axis=0) - alpha
        resid[m] = X_tr[m] - alpha - gamma_hat[s]

    sigma2 = np.maximum(np.mean(resid ** 2, axis=0), 1e-8)
    sigma = np.sqrt(sigma2)
    Z_tr = (X_tr - alpha) / sigma

    gamma_star = {}
    delta_star = {}
    for s in unique_sites:
        m = sites_tr == s
        n_s = site_n[s]
        g_s = Z_tr[m].mean(axis=0)
        d_s = np.maximum(Z_tr[m].var(axis=0, ddof=1 if n_s > 1 else 0), 1e-6)

        # Method-of-moments empirical Bayes priors across features
        gamma_bar = float(np.mean(g_s))
        tau2 = float(max(np.var(g_s, ddof=1), 1e-6))

        m_d = float(np.mean(d_s))
        s2_d = float(max(np.var(d_s, ddof=1), 1e-6))
        lam = (m_d ** 2) / s2_d + 2.0
        theta = m_d * (lam - 1.0)

        # Closed-form EB shrinkage (1-step parametric L/S update)
        g_star = (n_s * tau2 * g_s + d_s * gamma_bar) / (n_s * tau2 + d_s)
        ss_s = np.sum((Z_tr[m] - g_star) ** 2, axis=0)
        d_star = (theta + 0.5 * ss_s) / (0.5 * n_s + lam - 1.0)
        gamma_star[s] = g_star
        delta_star[s] = np.sqrt(np.maximum(d_star, 1e-6))

    return {
        "alpha": alpha,
        "sigma": sigma,
        "gamma_star": gamma_star,
        "delta_star": delta_star,
    }


def apply_combat(X: np.ndarray, sites: np.ndarray, params: dict, transductive_adapt_unseen: bool = False) -> np.ndarray:
    """Apply ComBat parameters. Unseen sites get neutral (gamma=0, delta=1) unless transductive=True."""
    alpha = params["alpha"]
    sigma = params["sigma"]
    Z = (X - alpha) / sigma
    out = np.empty_like(X)
    for s in np.unique(sites):
        m = sites == s
        if s in params["gamma_star"]:
            g_s = params["gamma_star"][s]
            d_s = params["delta_star"][s]
            out[m] = ((Z[m] - g_s) / d_s) * sigma + alpha
        elif transductive_adapt_unseen:
            # Transductive: estimate unseen site EB parameters from its unlabeled Z[m]
            n_s = int(m.sum())
            g_s = Z[m].mean(axis=0)
            d_s = np.sqrt(np.maximum(Z[m].var(axis=0, ddof=1 if n_s > 1 else 0), 1e-6))
            out[m] = ((Z[m] - g_s) / d_s) * sigma + alpha
        else:
            # Non-transductive main analysis: neutral (gamma=0, delta=1) -> unchanged
            out[m] = X[m]
    return out


# ---------------------------------------------------------------------------
# 4. Metrics, Thresholding & Bootstrap
# ---------------------------------------------------------------------------

def best_threshold_bal_acc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_s = 0.50, -1.0
    for t in np.linspace(0.25, 0.75, 21):
        s = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if s > best_s:
            best_s = s
            best_t = float(t)
    return round(best_t, 4)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: Optional[np.ndarray] = None, tau: float = 0.50) -> dict:
    if y_pred is None:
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


def paired_bootstrap_vs_stage_a(y_true: np.ndarray, store: dict, seeds: List[int], base_key: str, target_key: str, n_boot: int = 2000, boot_seed: int = 42) -> dict:
    rng = np.random.default_rng(boot_seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    t_aucs, d_aucs, d_bals = [], [], []
    is_det = len(seeds) == 1
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]
        ta_s, da_s, db_s = [], [], []
        for s_idx, s in enumerate(seeds):
            # Target may be deterministic (1 seed stored as seed42) while base has 3 seeds
            t_run = store[target_key][0] if len(store[target_key]) == 1 else store[target_key][s_idx]
            b_run = store[base_key][s_idx]
            tp = np.asarray(t_run["probs"])[b_idx]
            bp = np.asarray(b_run["probs"])[b_idx]
            tpr = np.asarray(t_run["preds"])[b_idx]
            bpr = np.asarray(b_run["preds"])[b_idx]
            ta = roc_auc_score(yt, tp)
            ba = roc_auc_score(yt, bp)
            ta_s.append(ta)
            da_s.append(ta - ba)
            db_s.append(balanced_accuracy_score(yt, tpr) - balanced_accuracy_score(yt, bpr))
        t_aucs.append(np.mean(ta_s))
        d_aucs.append(np.mean(da_s))
        d_bals.append(np.mean(db_s))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "roc_auc_ci95": ci95(t_aucs),
        "frac_auc_gt_050": float(np.mean(np.array(t_aucs) > 0.5)),
        "delta_auc_mean": float(np.mean(d_aucs)),
        "delta_auc_ci95": ci95(d_aucs),
        "frac_delta_auc_gt_0": float(np.mean(np.array(d_aucs) > 0)),
        "delta_bal_acc_mean": float(np.mean(d_bals)),
        "delta_bal_acc_ci95": ci95(d_bals),
        "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_bals) > 0)),
        "deterministic": is_det,
    }


# ---------------------------------------------------------------------------
# 5. Model Runners (RF + Regularized Linear with Inner Site-Grouped CV)
# ---------------------------------------------------------------------------

def run_rf_fold(X_tr: np.ndarray, y_tr: np.ndarray, sites_tr: np.ndarray, X_te: np.ndarray, seed: int) -> Tuple[np.ndarray, float]:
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

    logo = LeaveOneGroupOut()
    oof_p = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in logo.split(X_tr, y_tr, groups=sites_tr):
        p = make_pipe()
        p.fit(X_tr[itr], y_tr[itr])
        oof_p[iva] = p.predict_proba(X_tr[iva])[:, 1]
    tau = best_threshold_bal_acc(y_tr, oof_p)

    full_pipe = make_pipe()
    full_pipe.fit(X_tr, y_tr)
    return full_pipe.predict_proba(X_te)[:, 1], tau


def _make_linear_clf(model_name: str, C: float, l1_ratio: float, seed: int):
    if model_name == "l2_lr":
        return LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=2000, random_state=seed)
    if model_name == "elastic_net_lr":
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", class_weight="balanced", max_iter=1500, tol=5e-3, random_state=seed)
    if model_name == "linear_svm":
        return CalibratedClassifierCV(
            LinearSVC(C=C, class_weight="balanced", dual="auto", max_iter=5000, tol=1e-3, random_state=seed),
            method="sigmoid",
            cv=3,
        )
    raise ValueError(model_name)


def run_linear_tuned_fold(model_name: str, X_tr: np.ndarray, y_tr: np.ndarray, sites_tr: np.ndarray, X_te: np.ndarray, seed: int) -> Tuple[np.ndarray, float, dict]:
    """Tune (k, C, l1_ratio) via inner site-grouped LOIO CV within training data only."""
    logo = LeaveOneGroupOut()
    splits = list(logo.split(X_tr, y_tr, groups=sites_tr))

    # Precompute inner fold scaled matrices for each k to avoid redundant work
    l1_grid = GRID_L1_RATIO if model_name == "elastic_net_lr" else [0.0]
    best_auc = -1.0
    best_cfg = {"k": 100, "C": 0.1, "l1_ratio": l1_grid[0]}
    best_oof = None

    for k in GRID_K:
        k_val = X_tr.shape[1] if k == "all" else min(int(k), X_tr.shape[1])
        # Prepare inner folds for this k
        fold_data = []
        for itr, iva in splits:
            imp = SimpleImputer(strategy="median")
            vt = VarianceThreshold(threshold=1e-6)
            sc = StandardScaler()
            sel = SelectKBest(f_classif, k=min(k_val, X_tr[itr].shape[1]))
            X_itr = vt.fit_transform(imp.fit_transform(X_tr[itr]))
            X_iva = vt.transform(imp.transform(X_tr[iva]))
            X_itr = sc.fit_transform(X_itr)
            X_iva = sc.transform(X_iva)
            if k != "all":
                sel = SelectKBest(f_classif, k=min(k_val, X_itr.shape[1]))
                X_itr = sel.fit_transform(X_itr, y_tr[itr])
                X_iva = sel.transform(X_iva)
            fold_data.append((itr, iva, X_itr, X_iva))

        for C in GRID_C:
            for l1r in l1_grid:
                oof_p = np.zeros(len(y_tr), dtype=np.float64)
                for itr, iva, X_itr, X_iva in fold_data:
                    clf = _make_linear_clf(model_name, C, l1r, seed)
                    clf.fit(X_itr, y_tr[itr])
                    oof_p[iva] = clf.predict_proba(X_iva)[:, 1]
                auc = float(roc_auc_score(y_tr, oof_p))
                if auc > best_auc:
                    best_auc = auc
                    best_cfg = {"k": k, "C": C, "l1_ratio": l1r}
                    best_oof = oof_p

    tau = best_threshold_bal_acc(y_tr, best_oof)

    # Refit on full training fold with best_cfg
    imp = SimpleImputer(strategy="median")
    vt = VarianceThreshold(threshold=1e-6)
    sc = StandardScaler()
    X_tr_p = sc.fit_transform(vt.fit_transform(imp.fit_transform(X_tr)))
    X_te_p = sc.transform(vt.transform(imp.transform(X_te)))
    if best_cfg["k"] != "all":
        sel = SelectKBest(f_classif, k=min(int(best_cfg["k"]), X_tr_p.shape[1]))
        X_tr_p = sel.fit_transform(X_tr_p, y_tr)
        X_te_p = sel.transform(X_te_p)

    clf = _make_linear_clf(model_name, best_cfg["C"], best_cfg["l1_ratio"], seed)
    clf.fit(X_tr_p, y_tr)
    return clf.predict_proba(X_te_p)[:, 1], tau, best_cfg


# ---------------------------------------------------------------------------
# 6. Full Study Runner (Stages A -> D)
# ---------------------------------------------------------------------------

def run_study(study_name: str, X_fz: np.ndarray, ts_list: List[np.ndarray], y: np.ndarray, sites: np.ndarray, smoke_only: bool = False) -> dict:
    t_start = time.perf_counter()
    unique_sites = sorted(np.unique(sites).tolist())
    print(f"\n================ {study_name} (N={len(y)}, TDC={(y==0).sum()}, ADHD={(y==1).sum()}, sites={unique_sites}) ================")

    t_lw0 = time.perf_counter()
    covs = compute_ledoit_wolf_covs(ts_list)
    print(f"Computed Ledoit-Wolf covariances in {time.perf_counter() - t_lw0:.2f}s (shape={covs.shape})")

    # Precompute fold-specific tangent features & ComBat features (strictly inside each LOIO fold)
    t_fold0 = time.perf_counter()
    fold_cache = {}
    for site in unique_sites:
        tr_idx = np.where(sites != site)[0]
        te_idx = np.where(sites == site)[0]
        G_ref = fit_frechet_mean(covs[tr_idx])
        T_tr = project_tangent(covs[tr_idx], G_ref)
        T_te = project_tangent(covs[te_idx], G_ref)
        cb_params = fit_combat_params(T_tr, sites[tr_idx])
        C_tr = apply_combat(T_tr, sites[tr_idx], cb_params, transductive_adapt_unseen=False)
        C_te_nontrans = apply_combat(T_te, sites[te_idx], cb_params, transductive_adapt_unseen=False)
        C_te_trans = apply_combat(T_te, sites[te_idx], cb_params, transductive_adapt_unseen=True)
        fold_cache[site] = {
            "tr_idx": tr_idx, "te_idx": te_idx,
            "FZ_tr": X_fz[tr_idx], "FZ_te": X_fz[te_idx],
            "T_tr": T_tr, "T_te": T_te,
            "C_tr": C_tr, "C_te": C_te_nontrans, "C_te_trans": C_te_trans,
        }
    print(f"Prepared all {len(unique_sites)} LOIO fold representations (Fréchet + Tangent + ComBat) in {time.perf_counter() - t_fold0:.2f}s")

    if smoke_only:
        s0 = unique_sites[0]
        fc = fold_cache[s0]
        t0 = time.perf_counter()
        run_linear_tuned_fold("elastic_net_lr", fc["T_tr"], y[fc["tr_idx"]], sites[fc["tr_idx"]], fc["T_te"], 42)
        dt_enet = time.perf_counter() - t0
        t0 = time.perf_counter()
        run_linear_tuned_fold("l2_lr", fc["T_tr"], y[fc["tr_idx"]], sites[fc["tr_idx"]], fc["T_te"], 42)
        dt_l2 = time.perf_counter() - t0
        t0 = time.perf_counter()
        run_linear_tuned_fold("linear_svm", fc["T_tr"], y[fc["tr_idx"]], sites[fc["tr_idx"]], fc["T_te"], 42)
        dt_svm = time.perf_counter() - t0
        print(f"SMOKE {study_name} fold={s0}: elastic_net_lr={dt_enet:.1f}s, l2_lr={dt_l2:.1f}s, linear_svm={dt_svm:.1f}s")
        return {"smoke_dt": {"enet": dt_enet, "l2": dt_l2, "svm": dt_svm}}

    configs = [
        ("A_fisher_z_rf", "rf", "FZ_tr", "FZ_te", SEEDS),
        ("B_tangent_rf", "rf", "T_tr", "T_te", SEEDS),
        ("C_tangent_combat_rf", "rf", "C_tr", "C_te", SEEDS),
        ("C_trans_tangent_combat_rf", "rf", "C_tr", "C_te_trans", SEEDS),
        ("D_tangent_l2_lr", "l2_lr", "T_tr", "T_te", [42]),
        ("D_tangent_linear_svm", "linear_svm", "T_tr", "T_te", SEEDS),
        ("D_tangent_elastic_net_lr", "elastic_net_lr", "T_tr", "T_te", SEEDS),
        ("D_combat_l2_lr", "l2_lr", "C_tr", "C_te", [42]),
        ("D_combat_linear_svm", "linear_svm", "C_tr", "C_te", SEEDS),
        ("D_combat_elastic_net_lr", "elastic_net_lr", "C_tr", "C_te", SEEDS),
        ("D_combat_trans_l2_lr", "l2_lr", "C_tr", "C_te_trans", [42]),
        ("D_combat_trans_linear_svm", "linear_svm", "C_tr", "C_te_trans", SEEDS),
        ("D_combat_trans_elastic_net_lr", "elastic_net_lr", "C_tr", "C_te_trans", SEEDS),
    ]

    results = {}
    oof_store = {}

    for cfg_name, learner, k_tr, k_te, cfg_seeds in configs:
        seed_runs = []
        oof_runs = []
        t_cfg0 = time.perf_counter()
        for seed in cfg_seeds:
            oof_probs = np.zeros(len(y), dtype=np.float64)
            oof_preds = np.zeros(len(y), dtype=int)
            per_site = {}
            chosen_cfgs = {}

            for site in unique_sites:
                fc = fold_cache[site]
                tr_idx, te_idx = fc["tr_idx"], fc["te_idx"]
                if learner == "rf":
                    probs, tau = run_rf_fold(fc[k_tr], y[tr_idx], sites[tr_idx], fc[k_te], seed)
                else:
                    probs, tau, bcfg = run_linear_tuned_fold(learner, fc[k_tr], y[tr_idx], sites[tr_idx], fc[k_te], seed)
                    chosen_cfgs[site] = bcfg

                preds = (probs >= tau).astype(int)
                oof_probs[te_idx] = probs
                oof_preds[te_idx] = preds
                per_site[site] = compute_metrics(y[te_idx], probs, y_pred=preds)

            pooled = compute_metrics(y, oof_probs, y_pred=oof_preds)
            pooled["per_site"] = per_site
            pooled["chosen_cfgs"] = chosen_cfgs
            seed_runs.append(pooled)
            oof_runs.append({"probs": oof_probs.tolist(), "preds": oof_preds.tolist()})

        agg = {}
        for m in ["roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1"]:
            vals = [r[m] for r in seed_runs]
            agg[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        agg["seeds"] = cfg_seeds
        agg["seed_runs"] = seed_runs
        agg["elapsed_s"] = round(time.perf_counter() - t_cfg0, 2)
        oof_store[cfg_name] = oof_runs
        agg["bootstrap_vs_A"] = paired_bootstrap_vs_stage_a(y, oof_store, SEEDS, "A_fisher_z_rf", cfg_name)
        results[cfg_name] = agg

        print(
            f"[{cfg_name:30s}] AUC={agg['roc_auc']['mean']:.4f}±{agg['roc_auc']['std']:.4f} "
            f"BalAcc={agg['balanced_accuracy']['mean']:.4f}±{agg['balanced_accuracy']['std']:.4f} "
            f"Sens={agg['sensitivity']['mean']:.4f} Spec={agg['specificity']['mean']:.4f} "
            f"ΔAUC={agg['bootstrap_vs_A']['delta_auc_mean']:+.4f} {agg['bootstrap_vs_A']['delta_auc_ci95']} "
            f"({agg['elapsed_s']:.1f}s)"
        )

    print(f"Finished {study_name} in {(time.perf_counter() - t_start)/60:.2f} min")
    return {"n": int(len(y)), "tdc": int((y == 0).sum()), "adhd": int((y == 1).sum()), "configs": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    X1, ts1, y1, s1 = load_study1_dev()
    X2, ts2, y2, s2 = load_study2_564()

    if args.smoke:
        r1 = run_study("Study1_N133", X1, ts1, y1, s1, smoke_only=True)
        r2 = run_study("Study2_N564", X2, ts2, y2, s2, smoke_only=True)
        # Estimate total: 7 folds * 3 seeds * 2 (no-combat + combat + transductive=3)
        est_s = (
            7 * (3 * r1["smoke_dt"]["enet"] * 3 + r1["smoke_dt"]["l2"] * 3 + 3 * r1["smoke_dt"]["svm"] * 3)
            + 5 * (3 * r2["smoke_dt"]["enet"] * 3 + r2["smoke_dt"]["l2"] * 3 + 3 * r2["smoke_dt"]["svm"] * 3)
            + 200
        )
        print(f"\nESTIMATED TOTAL RUNTIME (Study 1 + Study 2, all Stages A-D): ~{est_s/60:.1f} min")
        return

    out = {
        "study1_n133": run_study("Study1_N133", X1, ts1, y1, s1, smoke_only=False),
        "study2_n564": run_study("Study2_N564", X2, ts2, y2, s2, smoke_only=False),
    }
    (OUT_DIR / "connectivity_v2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved connectivity_v2_results.json")


if __name__ == "__main__":
    main()
