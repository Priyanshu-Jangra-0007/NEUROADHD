"""Exploratory Phenotype (Age, Sex, Handedness) vs fMRI (Balanced RF) vs 50/50 Average.

Isolated in experiments/phenotype/. Does not modify any existing files.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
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

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]


def harmonize_handedness(raw_series: pd.Series) -> np.ndarray:
    """Convert -999 -> NaN; map categorical {2, 3} -> 0.5 (ambidextrous), negative EHI -> 0.0, [0,1] -> [0,1]."""
    vals = pd.to_numeric(raw_series, errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for i, v in enumerate(vals):
        if np.isnan(v) or v == -999.0:
            out[i] = np.nan
        elif v in (2.0, 3.0):
            out[i] = 0.5
        elif v < 0.0:
            out[i] = 0.0
        elif v > 1.0:
            out[i] = 1.0
        else:
            out[i] = v
    return out


def load_pheno_lookup() -> pd.DataFrame:
    p2 = pd.read_csv(
        ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv",
        sep="\t",
        dtype=str,
    )
    p2["sid_norm"] = p2["ScanDir ID"].astype(str).str.strip().str.lstrip("0").replace("", "0")
    p2["age_num"] = pd.to_numeric(p2["Age"], errors="coerce")
    p2.loc[p2["age_num"] == -999, "age_num"] = np.nan
    p2["sex_num"] = pd.to_numeric(p2["Gender"], errors="coerce")
    p2.loc[p2["sex_num"] == -999, "sex_num"] = np.nan
    p2["hand_num"] = harmonize_handedness(p2["Handedness"])
    return p2[["sid_norm", "age_num", "sex_num", "hand_num"]].drop_duplicates("sid_norm")


def load_study1(pheno_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(ROOT / "NeuroADHD/data/adhd200/features/cc200/cc200_connectivity_features.csv")
    dev = df[df["site"] != "Peking_2"].reset_index(drop=True)
    dev["sid_norm"] = dev["subject_id"].astype(int).astype(str)
    dev = dev.merge(pheno_df, on="sid_norm", how="left")
    assert len(dev) == 133
    roi_cols = [c for c in dev.columns if c.startswith("ROI_")]
    assert len(roi_cols) == 19900
    X_fmri = dev[roi_cols].to_numpy(dtype=np.float64)
    X_pheno = dev[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    y = dev["diagnosis"].to_numpy(dtype=int)
    sites = dev["site"].to_numpy()
    return X_pheno, X_fmri, y, sites


def load_study2(pheno_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz", allow_pickle=True)
    mask = z["exclude_primary_050"] == 0
    sids = [str(s).strip().lstrip("0") or "0" for s in z["subject_ids"][mask]]
    sites = z["institutions"][mask]
    X_fmri = z["pearson_z_edges"][mask].astype(np.float64)

    dx_map: Dict[str, int] = {}
    with open(ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv", "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = str(row.get("ScanDir ID", "")).strip().lstrip("0") or "0"
            dx = str(row.get("DX", "")).strip()
            if dx == "0":
                dx_map[sid] = 0
            elif dx in {"1", "2", "3"}:
                dx_map[sid] = 1
    y = np.array([dx_map[s] for s in sids], dtype=int)

    df_p = pd.DataFrame({"sid_norm": sids}).merge(pheno_df, on="sid_norm", how="left")
    X_pheno = df_p[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    assert len(y) == 564 and X_fmri.shape == (564, 17955) and X_pheno.shape == (564, 3)
    return X_pheno, X_fmri, y, sites


def best_threshold_bal_acc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_t, best_s = 0.50, -1.0
    for t in np.linspace(0.25, 0.75, 21):
        s = balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if s > best_s:
            best_s = s
            best_t = float(t)
    return round(best_t, 4)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict:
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


def make_pheno_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def make_fmri_pipe(study_id: int, seed: int) -> Pipeline:
    if study_id == 1:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(0.0)),
            ("scaler", StandardScaler()),
            ("sel", SelectKBest(f_classif, k=100)),
            ("rf", RandomForestClassifier(n_estimators=50, max_depth=3, max_features="sqrt", class_weight="balanced", random_state=seed)),
        ])
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(1e-6)),
        ("scaler", StandardScaler()),
        ("sel", SelectKBest(f_classif, k=1000)),
        ("rf", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=seed, n_jobs=1)),
    ])


def paired_bootstrap_ci(y_true: np.ndarray, store: dict, n_boot: int = 2000, boot_seed: int = 42) -> dict:
    rng = np.random.default_rng(boot_seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    aucs = {k: [] for k in ["pheno", "fmri", "comb"]}
    d_vs_pheno_auc, d_vs_pheno_bal = [], []
    d_vs_fmri_auc, d_vs_fmri_bal = [], []

    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]

        p_ph = np.asarray(store["pheno"][0]["probs"])[b_idx]
        pr_ph = np.asarray(store["pheno"][0]["preds"])[b_idx]
        auc_ph = roc_auc_score(yt, p_ph)
        bal_ph = balanced_accuracy_score(yt, pr_ph)
        aucs["pheno"].append(auc_ph)

        a_f, a_c, df_a, df_b, dp_a, dp_b = [], [], [], [], [], []
        for s_idx in range(len(SEEDS)):
            p_fm = np.asarray(store["fmri"][s_idx]["probs"])[b_idx]
            pr_fm = np.asarray(store["fmri"][s_idx]["preds"])[b_idx]
            p_cb = np.asarray(store["comb"][s_idx]["probs"])[b_idx]
            pr_cb = np.asarray(store["comb"][s_idx]["preds"])[b_idx]

            auc_fm = roc_auc_score(yt, p_fm)
            bal_fm = balanced_accuracy_score(yt, pr_fm)
            auc_cb = roc_auc_score(yt, p_cb)
            bal_cb = balanced_accuracy_score(yt, pr_cb)

            a_f.append(auc_fm)
            a_c.append(auc_cb)
            dp_a.append(auc_cb - auc_ph)
            dp_b.append(bal_cb - bal_ph)
            df_a.append(auc_cb - auc_fm)
            df_b.append(bal_cb - bal_fm)

        aucs["fmri"].append(np.mean(a_f))
        aucs["comb"].append(np.mean(a_c))
        d_vs_pheno_auc.append(np.mean(dp_a))
        d_vs_pheno_bal.append(np.mean(dp_b))
        d_vs_fmri_auc.append(np.mean(df_a))
        d_vs_fmri_bal.append(np.mean(df_b))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "pheno_auc_ci95": ci95(aucs["pheno"]),
        "pheno_frac_gt_050": float(np.mean(np.array(aucs["pheno"]) > 0.5)),
        "fmri_auc_ci95": ci95(aucs["fmri"]),
        "fmri_frac_gt_050": float(np.mean(np.array(aucs["fmri"]) > 0.5)),
        "comb_auc_ci95": ci95(aucs["comb"]),
        "comb_frac_gt_050": float(np.mean(np.array(aucs["comb"]) > 0.5)),
        "comb_minus_pheno": {
            "delta_auc_mean": float(np.mean(d_vs_pheno_auc)),
            "delta_auc_ci95": ci95(d_vs_pheno_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_vs_pheno_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_vs_pheno_bal)),
            "delta_bal_acc_ci95": ci95(d_vs_pheno_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_vs_pheno_bal) > 0)),
        },
        "comb_minus_fmri": {
            "delta_auc_mean": float(np.mean(d_vs_fmri_auc)),
            "delta_auc_ci95": ci95(d_vs_fmri_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_vs_fmri_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_vs_fmri_bal)),
            "delta_bal_acc_ci95": ci95(d_vs_fmri_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_vs_fmri_bal) > 0)),
        },
    }


def run_study(study_id: int, study_name: str, X_ph: np.ndarray, X_fm: np.ndarray, y: np.ndarray, sites: np.ndarray) -> dict:
    t0 = time.perf_counter()
    unique_sites = sorted(np.unique(sites).tolist())
    logo = LeaveOneGroupOut()

    # 1. Phenotype-only (deterministic)
    ph_oof_probs = np.zeros(len(y), dtype=np.float64)
    ph_oof_preds = np.zeros(len(y), dtype=int)
    ph_per_site = {}
    ph_inner_cache = {}
    for site in unique_sites:
        tr_idx = np.where(sites != site)[0]
        te_idx = np.where(sites == site)[0]
        inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
        for itr, iva in logo.split(X_ph[tr_idx], y[tr_idx], groups=sites[tr_idx]):
            p = make_pheno_pipe()
            p.fit(X_ph[tr_idx][itr], y[tr_idx][itr])
            inner_oof[iva] = p.predict_proba(X_ph[tr_idx][iva])[:, 1]
        tau_ph = best_threshold_bal_acc(y[tr_idx], inner_oof)
        full_p = make_pheno_pipe()
        full_p.fit(X_ph[tr_idx], y[tr_idx])
        probs = full_p.predict_proba(X_ph[te_idx])[:, 1]
        preds = (probs >= tau_ph).astype(int)
        ph_oof_probs[te_idx] = probs
        ph_oof_preds[te_idx] = preds
        ph_per_site[site] = compute_metrics(y[te_idx], probs, preds)
        ph_inner_cache[site] = (tr_idx, te_idx, inner_oof, probs)

    ph_pooled = compute_metrics(y, ph_oof_probs, ph_oof_preds)
    ph_pooled["per_site"] = ph_per_site

    # 2. fMRI-only (Balanced RF, 3 seeds) & 3. 50/50 Combined (3 seeds)
    store = {"pheno": [{"probs": ph_oof_probs.tolist(), "preds": ph_oof_preds.tolist()}], "fmri": [], "comb": []}
    fm_runs, cb_runs = [], []

    for seed in SEEDS:
        fm_probs = np.zeros(len(y), dtype=np.float64)
        fm_preds = np.zeros(len(y), dtype=int)
        cb_probs = np.zeros(len(y), dtype=np.float64)
        cb_preds = np.zeros(len(y), dtype=int)
        fm_ps, cb_ps = {}, {}

        for site in unique_sites:
            tr_idx, te_idx, ph_inner, ph_te_probs = ph_inner_cache[site]
            fm_inner = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, iva in logo.split(X_fm[tr_idx], y[tr_idx], groups=sites[tr_idx]):
                p = make_fmri_pipe(study_id, seed)
                p.fit(X_fm[tr_idx][itr], y[tr_idx][itr])
                fm_inner[iva] = p.predict_proba(X_fm[tr_idx][iva])[:, 1]
            tau_fm = best_threshold_bal_acc(y[tr_idx], fm_inner)
            tau_cb = best_threshold_bal_acc(y[tr_idx], 0.5 * ph_inner + 0.5 * fm_inner)

            full_fm = make_fmri_pipe(study_id, seed)
            full_fm.fit(X_fm[tr_idx], y[tr_idx])
            p_fm_te = full_fm.predict_proba(X_fm[te_idx])[:, 1]
            p_cb_te = 0.5 * ph_te_probs + 0.5 * p_fm_te

            pr_fm = (p_fm_te >= tau_fm).astype(int)
            pr_cb = (p_cb_te >= tau_cb).astype(int)

            fm_probs[te_idx], fm_preds[te_idx] = p_fm_te, pr_fm
            cb_probs[te_idx], cb_preds[te_idx] = p_cb_te, pr_cb
            fm_ps[site] = compute_metrics(y[te_idx], p_fm_te, pr_fm)
            cb_ps[site] = compute_metrics(y[te_idx], p_cb_te, pr_cb)

        m_fm = compute_metrics(y, fm_probs, fm_preds)
        m_fm["per_site"] = fm_ps
        m_cb = compute_metrics(y, cb_probs, cb_preds)
        m_cb["per_site"] = cb_ps
        fm_runs.append(m_fm)
        cb_runs.append(m_cb)
        store["fmri"].append({"probs": fm_probs.tolist(), "preds": fm_preds.tolist()})
        store["comb"].append({"probs": cb_probs.tolist(), "preds": cb_preds.tolist()})

    def agg(runs):
        out = {}
        for k in ["roc_auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity", "precision", "f1"]:
            vals = [r[k] for r in runs]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        out["seed_runs"] = runs
        return out

    boot = paired_bootstrap_ci(y, store)
    res = {
        "n": int(len(y)),
        "tdc": int((y == 0).sum()),
        "adhd": int((y == 1).sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phenotype_only": agg([ph_pooled]),
        "fmri_only": agg(fm_runs),
        "combined_50_50": agg(cb_runs),
        "bootstrap_95ci": boot,
    }
    print(f"\n=== {study_name} ({res['elapsed_s']:.1f}s) ===")
    for lbl, key in [("Phenotype L2-LR", "phenotype_only"), ("fMRI Balanced RF", "fmri_only"), ("50/50 Combined", "combined_50_50")]:
        v = res[key]
        print(f"  {lbl:18s}: AUC={v['roc_auc']['mean']:.4f}±{v['roc_auc']['std']:.4f} | BalAcc={v['balanced_accuracy']['mean']:.4f}±{v['balanced_accuracy']['std']:.4f} | Sens={v['sensitivity']['mean']:.4f} | Spec={v['specificity']['mean']:.4f}")
    print("  Bootstrap:", json.dumps(boot, indent=2))
    return res


def main():
    pheno_df = load_pheno_lookup()
    Xp1, Xf1, y1, s1 = load_study1(pheno_df)
    Xp2, Xf2, y2, s2 = load_study2(pheno_df)
    out = {
        "study1_n133": run_study(1, "Study1_N133", Xp1, Xf1, y1, s1),
        "study2_n564": run_study(2, "Study2_N564", Xp2, Xf2, y2, s2),
    }
    (OUT_DIR / "phenotype_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved phenotype_results.json")


if __name__ == "__main__":
    main()
