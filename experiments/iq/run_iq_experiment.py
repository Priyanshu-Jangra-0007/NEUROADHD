"""Exploratory IQ Experiment in experiments/iq/ (N=564 Primary & N=522 Sensitivity).

Does not modify any existing files.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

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

ROOT = Path("/Users/apple/Documents/Codex/2026-09-29/down")
OUT_DIR = Path(__file__).resolve().parent
SEEDS = [42, 100, 2026]


def harmonize_handedness(raw_series: pd.Series) -> np.ndarray:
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


def load_study2_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X_a (3: age,sex,hand), X_b (5: age,sex,hand,full4_iq,missing_iq), X_conn (17955), y, sites."""
    z = np.load(ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz", allow_pickle=True)
    mask = z["exclude_primary_050"] == 0
    sids = [str(s).strip().lstrip("0") or "0" for s in z["subject_ids"][mask]]
    sites = z["institutions"][mask]
    X_conn = z["pearson_z_edges"][mask].astype(np.float64)

    p2 = pd.read_csv(ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv", sep="\t", dtype=str)
    p2["sid_norm"] = p2["ScanDir ID"].astype(str).str.strip().str.lstrip("0").replace("", "0")
    p2["age_num"] = pd.to_numeric(p2["Age"], errors="coerce")
    p2.loc[p2["age_num"] == -999, "age_num"] = np.nan
    p2["sex_num"] = pd.to_numeric(p2["Gender"], errors="coerce")
    p2.loc[p2["sex_num"] == -999, "sex_num"] = np.nan
    p2["hand_num"] = harmonize_handedness(p2["Handedness"])
    p2["iq_num"] = pd.to_numeric(p2["Full4 IQ"], errors="coerce")
    p2.loc[p2["iq_num"] == -999, "iq_num"] = np.nan
    p2["missing_iq"] = p2["iq_num"].isna().astype(np.float64)

    dx_map: Dict[str, int] = {}
    for _, row in p2.iterrows():
        dx = str(row["DX"]).strip()
        if dx == "0":
            dx_map[row["sid_norm"]] = 0
        elif dx in {"1", "2", "3"}:
            dx_map[row["sid_norm"]] = 1
    y = np.array([dx_map[s] for s in sids], dtype=int)

    df_p = pd.DataFrame({"sid_norm": sids}).merge(
        p2[["sid_norm", "age_num", "sex_num", "hand_num", "iq_num", "missing_iq"]].drop_duplicates("sid_norm"),
        on="sid_norm",
        how="left",
    )
    X_a = df_p[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    X_b = df_p[["age_num", "sex_num", "hand_num", "iq_num", "missing_iq"]].to_numpy(dtype=np.float64)
    assert len(y) == 564 and X_conn.shape == (564, 17955)
    return X_a, X_b, X_conn, y, sites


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


def make_lr_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def make_rf_pipe(seed: int) -> Pipeline:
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

    aucs = {k: [] for k in ["a", "b", "c"]}
    d_ba_auc, d_ba_bal = [], []
    d_cb_auc, d_cb_bal = [], []

    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]

        pa = np.asarray(store["a"][0]["probs"])[b_idx]
        pra = np.asarray(store["a"][0]["preds"])[b_idx]
        pb = np.asarray(store["b"][0]["probs"])[b_idx]
        prb = np.asarray(store["b"][0]["preds"])[b_idx]

        aa, ab = roc_auc_score(yt, pa), roc_auc_score(yt, pb)
        ba, bb = balanced_accuracy_score(yt, pra), balanced_accuracy_score(yt, prb)
        aucs["a"].append(aa)
        aucs["b"].append(ab)
        d_ba_auc.append(ab - aa)
        d_ba_bal.append(bb - ba)

        ac_s, dcb_a, dcb_b = [], [], []
        for s_idx in range(len(SEEDS)):
            pc = np.asarray(store["c"][s_idx]["probs"])[b_idx]
            prc = np.asarray(store["c"][s_idx]["preds"])[b_idx]
            ac = roc_auc_score(yt, pc)
            bc = balanced_accuracy_score(yt, prc)
            ac_s.append(ac)
            dcb_a.append(ac - ab)
            dcb_b.append(bc - bb)
        aucs["c"].append(np.mean(ac_s))
        d_cb_auc.append(np.mean(dcb_a))
        d_cb_bal.append(np.mean(dcb_b))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "auc_ci95_vs_050": {
            k: {"ci95": ci95(aucs[k]), "frac_gt_050": float(np.mean(np.array(aucs[k]) > 0.5))}
            for k in ["a", "b", "c"]
        },
        "b_minus_a": {
            "delta_auc_mean": float(np.mean(d_ba_auc)),
            "delta_auc_ci95": ci95(d_ba_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_ba_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_ba_bal)),
            "delta_bal_acc_ci95": ci95(d_ba_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_ba_bal) > 0)),
        },
        "c_minus_b": {
            "delta_auc_mean": float(np.mean(d_cb_auc)),
            "delta_auc_ci95": ci95(d_cb_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_cb_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_cb_bal)),
            "delta_bal_acc_ci95": ci95(d_cb_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_cb_bal) > 0)),
        },
    }


def run_regime(name: str, X_a: np.ndarray, X_b: np.ndarray, X_conn: np.ndarray, y: np.ndarray, sites: np.ndarray) -> dict:
    t0 = time.perf_counter()
    unique_sites = sorted(np.unique(sites).tolist())
    logo = LeaveOneGroupOut()

    # Deterministic (a) and (b)
    det_cache = {}
    det_runs = {}
    store = {"a": [], "b": [], "c": []}
    for key, X_in in [("a", X_a), ("b", X_b)]:
        oof_p = np.zeros(len(y), dtype=np.float64)
        oof_pr = np.zeros(len(y), dtype=int)
        ps = {}
        det_cache[key] = {}
        for site in unique_sites:
            tr_idx = np.where(sites != site)[0]
            te_idx = np.where(sites == site)[0]
            inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, iva in logo.split(X_in[tr_idx], y[tr_idx], groups=sites[tr_idx]):
                p = make_lr_pipe()
                p.fit(X_in[tr_idx][itr], y[tr_idx][itr])
                inner_oof[iva] = p.predict_proba(X_in[tr_idx][iva])[:, 1]
            tau = best_threshold_bal_acc(y[tr_idx], inner_oof)
            fp = make_lr_pipe().fit(X_in[tr_idx], y[tr_idx])
            te_p = fp.predict_proba(X_in[te_idx])[:, 1]
            te_pr = (te_p >= tau).astype(int)
            oof_p[te_idx], oof_pr[te_idx] = te_p, te_pr
            ps[site] = compute_metrics(y[te_idx], te_p, te_pr)
            det_cache[key][site] = (tr_idx, te_idx, inner_oof, te_p)
        m = compute_metrics(y, oof_p, oof_pr)
        m["per_site"] = ps
        det_runs[key] = [m]
        store[key] = [{"probs": oof_p.tolist(), "preds": oof_pr.tolist()}]

    # (c) 50/50 of (b) + connectivity RF across 3 seeds
    c_runs = []
    for seed in SEEDS:
        oof_p = np.zeros(len(y), dtype=np.float64)
        oof_pr = np.zeros(len(y), dtype=int)
        ps = {}
        for site in unique_sites:
            tr_idx, te_idx, b_in, b_te = det_cache["b"][site]
            rf_in = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, iva in logo.split(X_conn[tr_idx], y[tr_idx], groups=sites[tr_idx]):
                p = make_rf_pipe(seed).fit(X_conn[tr_idx][itr], y[tr_idx][itr])
                rf_in[iva] = p.predict_proba(X_conn[tr_idx][iva])[:, 1]
            c_in = 0.5 * b_in + 0.5 * rf_in
            tau_c = best_threshold_bal_acc(y[tr_idx], c_in)
            rf_full = make_rf_pipe(seed).fit(X_conn[tr_idx], y[tr_idx])
            c_te = 0.5 * b_te + 0.5 * rf_full.predict_proba(X_conn[te_idx])[:, 1]
            pr_te = (c_te >= tau_c).astype(int)
            oof_p[te_idx], oof_pr[te_idx] = c_te, pr_te
            ps[site] = compute_metrics(y[te_idx], c_te, pr_te)
        m = compute_metrics(y, oof_p, oof_pr)
        m["per_site"] = ps
        c_runs.append(m)
        store["c"].append({"probs": oof_p.tolist(), "preds": oof_pr.tolist()})

    def agg(rlist):
        out = {}
        for m in ["roc_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]:
            vals = [r[m] for r in rlist]
            out[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        out["seed_runs"] = rlist
        return out

    boot = paired_bootstrap_ci(y, store)
    res = {
        "n": int(len(y)),
        "tdc": int((y == 0).sum()),
        "adhd": int((y == 1).sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "models": {"a": agg(det_runs["a"]), "b": agg(det_runs["b"]), "c": agg(c_runs)},
        "bootstrap_95ci": boot,
    }
    print(f"\n=== {name} (N={len(y)}, TDC={(y==0).sum()}, ADHD={(y==1).sum()}, {res['elapsed_s']:.1f}s) ===")
    for k, lbl in [("a", "(a) Age+Sex+Hand"), ("b", "(b) +Full4 IQ + miss"), ("c", "(c) 50/50 (b + RF)")]:
        mv = res["models"][k]
        print(f"  {lbl:24s} | AUC={mv['roc_auc']['mean']:.4f}±{mv['roc_auc']['std']:.4f} | Acc={mv['accuracy']['mean']:.4f} | BalAcc={mv['balanced_accuracy']['mean']:.4f} | Sens={mv['sensitivity']['mean']:.4f} | Spec={mv['specificity']['mean']:.4f}")
    print("  Bootstrap:", json.dumps(boot, indent=2))
    return res


def main() -> None:
    X_a, X_b, X_conn, y, sites = load_study2_data()

    # Diagnosis counts among subjects with vs without Full4 IQ
    has_iq = X_b[:, 4] == 0.0
    dx_iq = {
        "with_iq": {"total": int(has_iq.sum()), "tdc": int(((y == 0) & has_iq).sum()), "adhd": int(((y == 1) & has_iq).sum())},
        "without_iq": {"total": int((~has_iq).sum()), "tdc": int(((y == 0) & (~has_iq)).sum()), "adhd": int(((y == 1) & (~has_iq)).sum())},
    }
    print("Diagnosis counts by IQ availability:", dx_iq)

    res_564 = run_regime("Primary_5_Sites_N564", X_a, X_b, X_conn, y, sites)

    m4 = sites != "NeuroIMAGE"
    res_522 = run_regime("Sensitivity_4_Sites_N522", X_a[m4], X_b[m4], X_conn[m4], y[m4], sites[m4])

    out = {"diagnosis_by_iq": dx_iq, "primary_564": res_564, "sensitivity_522": res_522}
    (OUT_DIR / "iq_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved iq_results.json")


if __name__ == "__main__":
    main()
