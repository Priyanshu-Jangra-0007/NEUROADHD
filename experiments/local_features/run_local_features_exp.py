"""Part 2: Exploratory Study 2 (N=564) comparison of Connectivity, fALFF+ReHo, Phenotype, and 50/50 averages.

Isolated in experiments/local_features/. Does not modify any existing files.
"""
from __future__ import annotations

import csv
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


def load_all_study2_modalities() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load identical 564 subjects: X_conn (17955), X_local (380), X_pheno (3), y, sites."""
    z_conn = np.load(ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz", allow_pickle=True)
    mask = z_conn["exclude_primary_050"] == 0
    sids_conn = [str(s).strip().lstrip("0") or "0" for s in z_conn["subject_ids"][mask]]
    sites_conn = z_conn["institutions"][mask]
    X_conn = z_conn["pearson_z_edges"][mask].astype(np.float64)

    z_loc = np.load(OUT_DIR / "local_features_564.npz", allow_pickle=True)
    assert list(z_loc["sids"]) == sids_conn, "Subject ID order mismatch between conn and local!"
    X_local = np.hstack([z_loc["X_falff"], z_loc["X_reho"]]).astype(np.float64)
    assert X_local.shape == (564, 380) and np.isfinite(X_local).all()

    p2 = pd.read_csv(ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv", sep="\t", dtype=str)
    p2["sid_norm"] = p2["ScanDir ID"].astype(str).str.strip().str.lstrip("0").replace("", "0")
    p2["age_num"] = pd.to_numeric(p2["Age"], errors="coerce")
    p2.loc[p2["age_num"] == -999, "age_num"] = np.nan
    p2["sex_num"] = pd.to_numeric(p2["Gender"], errors="coerce")
    p2.loc[p2["sex_num"] == -999, "sex_num"] = np.nan
    p2["hand_num"] = harmonize_handedness(p2["Handedness"])

    dx_map: Dict[str, int] = {}
    for _, row in p2.iterrows():
        dx = str(row["DX"]).strip()
        if dx == "0":
            dx_map[row["sid_norm"]] = 0
        elif dx in {"1", "2", "3"}:
            dx_map[row["sid_norm"]] = 1
    y = np.array([dx_map[s] for s in sids_conn], dtype=int)

    df_p = pd.DataFrame({"sid_norm": sids_conn}).merge(
        p2[["sid_norm", "age_num", "sex_num", "hand_num"]].drop_duplicates("sid_norm"),
        on="sid_norm",
        how="left",
    )
    X_pheno = df_p[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    assert len(y) == 564 and int((y == 0).sum()) == 321 and int((y == 1).sum()) == 243
    return X_conn, X_local, X_pheno, y, sites_conn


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


def make_rf_pipe(n_features: int, seed: int) -> Pipeline:
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(1e-6)),
        ("scaler", StandardScaler()),
    ]
    if n_features > 1000:
        steps.append(("sel", SelectKBest(f_classif, k=1000)))
    # If n_features <= 1000 (e.g. 380 for fALFF+ReHo), use all 380 features
    steps.append(("rf", RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", random_state=seed, n_jobs=1)))
    return Pipeline(steps)


def make_pheno_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def paired_bootstrap_summary(y_true: np.ndarray, store: dict, n_boot: int = 2000, boot_seed: int = 42) -> dict:
    rng = np.random.default_rng(boot_seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    aucs = {k: [] for k in ["a", "b", "c", "d", "e"]}
    d_c_vs_a_auc, d_c_vs_a_bal = [], []
    d_e_vs_d_auc, d_e_vs_d_bal = [], []

    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]

        # (d) phenotype is deterministic
        p_d = np.asarray(store["d"][0]["probs"])[b_idx]
        pr_d = np.asarray(store["d"][0]["preds"])[b_idx]
        auc_d = roc_auc_score(yt, p_d)
        bal_d = balanced_accuracy_score(yt, pr_d)
        aucs["d"].append(auc_d)

        s_aucs = {k: [] for k in ["a", "b", "c", "e"]}
        dca_a, dca_b, ded_a, ded_b = [], [], [], []
        for s_idx in range(len(SEEDS)):
            pa = np.asarray(store["a"][s_idx]["probs"])[b_idx]
            pra = np.asarray(store["a"][s_idx]["preds"])[b_idx]
            pb = np.asarray(store["b"][s_idx]["probs"])[b_idx]
            pc = np.asarray(store["c"][s_idx]["probs"])[b_idx]
            prc = np.asarray(store["c"][s_idx]["preds"])[b_idx]
            pe = np.asarray(store["e"][s_idx]["probs"])[b_idx]
            pre = np.asarray(store["e"][s_idx]["preds"])[b_idx]

            aa = roc_auc_score(yt, pa)
            ab = roc_auc_score(yt, pb)
            ac = roc_auc_score(yt, pc)
            ae = roc_auc_score(yt, pe)

            s_aucs["a"].append(aa)
            s_aucs["b"].append(ab)
            s_aucs["c"].append(ac)
            s_aucs["e"].append(ae)

            dca_a.append(ac - aa)
            dca_b.append(balanced_accuracy_score(yt, prc) - balanced_accuracy_score(yt, pra))
            ded_a.append(ae - auc_d)
            ded_b.append(balanced_accuracy_score(yt, pre) - bal_d)

        for k in ["a", "b", "c", "e"]:
            aucs[k].append(np.mean(s_aucs[k]))
        d_c_vs_a_auc.append(np.mean(dca_a))
        d_c_vs_a_bal.append(np.mean(dca_b))
        d_e_vs_d_auc.append(np.mean(ded_a))
        d_e_vs_d_bal.append(np.mean(ded_b))

    def ci95(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "auc_ci95_vs_050": {
            k: {"ci95": ci95(aucs[k]), "frac_gt_050": float(np.mean(np.array(aucs[k]) > 0.5))}
            for k in ["a", "b", "c", "d", "e"]
        },
        "c_minus_a": {
            "delta_auc_mean": float(np.mean(d_c_vs_a_auc)),
            "delta_auc_ci95": ci95(d_c_vs_a_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_c_vs_a_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_c_vs_a_bal)),
            "delta_bal_acc_ci95": ci95(d_c_vs_a_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_c_vs_a_bal) > 0)),
        },
        "e_minus_d": {
            "delta_auc_mean": float(np.mean(d_e_vs_d_auc)),
            "delta_auc_ci95": ci95(d_e_vs_d_auc),
            "frac_delta_auc_gt_0": float(np.mean(np.array(d_e_vs_d_auc) > 0)),
            "delta_bal_acc_mean": float(np.mean(d_e_vs_d_bal)),
            "delta_bal_acc_ci95": ci95(d_e_vs_d_bal),
            "frac_delta_bal_acc_gt_0": float(np.mean(np.array(d_e_vs_d_bal) > 0)),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    X_conn, X_local, X_pheno, y, sites = load_all_study2_modalities()
    unique_sites = sorted(np.unique(sites).tolist())
    logo = LeaveOneGroupOut()

    # (d) Phenotype only (deterministic)
    d_probs = np.zeros(len(y), dtype=np.float64)
    d_preds = np.zeros(len(y), dtype=int)
    d_ps = {}
    pheno_cache = {}
    for site in unique_sites:
        tr_idx = np.where(sites != site)[0]
        te_idx = np.where(sites == site)[0]
        inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
        for itr, iva in logo.split(X_pheno[tr_idx], y[tr_idx], groups=sites[tr_idx]):
            p = make_pheno_pipe()
            p.fit(X_pheno[tr_idx][itr], y[tr_idx][itr])
            inner_oof[iva] = p.predict_proba(X_pheno[tr_idx][iva])[:, 1]
        tau_d = best_threshold_bal_acc(y[tr_idx], inner_oof)
        fp = make_pheno_pipe()
        fp.fit(X_pheno[tr_idx], y[tr_idx])
        pr_te = fp.predict_proba(X_pheno[te_idx])[:, 1]
        pd_te = (pr_te >= tau_d).astype(int)
        d_probs[te_idx], d_preds[te_idx] = pr_te, pd_te
        d_ps[site] = compute_metrics(y[te_idx], pr_te, pd_te)
        pheno_cache[site] = (tr_idx, te_idx, inner_oof, pr_te)

    d_pooled = compute_metrics(y, d_probs, d_preds)
    d_pooled["per_site"] = d_ps

    store = {"a": [], "b": [], "c": [], "d": [{"probs": d_probs.tolist(), "preds": d_preds.tolist()}], "e": []}
    runs = {"a": [], "b": [], "c": [], "d": [d_pooled], "e": []}

    for seed in SEEDS:
        probs_map = {k: np.zeros(len(y), dtype=np.float64) for k in ["a", "b", "c", "e"]}
        preds_map = {k: np.zeros(len(y), dtype=int) for k in ["a", "b", "c", "e"]}
        ps_map = {k: {} for k in ["a", "b", "c", "e"]}

        for site in unique_sites:
            tr_idx, te_idx, ph_in, ph_te = pheno_cache[site]
            in_a = np.zeros(len(tr_idx), dtype=np.float64)
            in_b = np.zeros(len(tr_idx), dtype=np.float64)
            for itr, iva in logo.split(X_conn[tr_idx], y[tr_idx], groups=sites[tr_idx]):
                pa = make_rf_pipe(X_conn.shape[1], seed)
                pa.fit(X_conn[tr_idx][itr], y[tr_idx][itr])
                in_a[iva] = pa.predict_proba(X_conn[tr_idx][iva])[:, 1]

                pb = make_rf_pipe(X_local.shape[1], seed)
                pb.fit(X_local[tr_idx][itr], y[tr_idx][itr])
                in_b[iva] = pb.predict_proba(X_local[tr_idx][iva])[:, 1]

            in_c = 0.5 * in_a + 0.5 * in_b
            in_e = 0.5 * in_c + 0.5 * ph_in

            tau_a = best_threshold_bal_acc(y[tr_idx], in_a)
            tau_b = best_threshold_bal_acc(y[tr_idx], in_b)
            tau_c = best_threshold_bal_acc(y[tr_idx], in_c)
            tau_e = best_threshold_bal_acc(y[tr_idx], in_e)

            fa = make_rf_pipe(X_conn.shape[1], seed).fit(X_conn[tr_idx], y[tr_idx])
            fb = make_rf_pipe(X_local.shape[1], seed).fit(X_local[tr_idx], y[tr_idx])

            te_a = fa.predict_proba(X_conn[te_idx])[:, 1]
            te_b = fb.predict_proba(X_local[te_idx])[:, 1]
            te_c = 0.5 * te_a + 0.5 * te_b
            te_e = 0.5 * te_c + 0.5 * ph_te

            for k, pr, tau in [("a", te_a, tau_a), ("b", te_b, tau_b), ("c", te_c, tau_c), ("e", te_e, tau_e)]:
                pd_k = (pr >= tau).astype(int)
                probs_map[k][te_idx] = pr
                preds_map[k][te_idx] = pd_k
                ps_map[k][site] = compute_metrics(y[te_idx], pr, pd_k)

        for k in ["a", "b", "c", "e"]:
            m = compute_metrics(y, probs_map[k], preds_map[k])
            m["per_site"] = ps_map[k]
            runs[k].append(m)
            store[k].append({"probs": probs_map[k].tolist(), "preds": preds_map[k].tolist()})

    def agg(rlist):
        out = {}
        for m in ["roc_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]:
            vals = [r[m] for r in rlist]
            out[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        out["seed_runs"] = rlist
        return out

    boot = paired_bootstrap_summary(y, store)
    summary = {
        "n": int(len(y)),
        "tdc": int((y == 0).sum()),
        "adhd": int((y == 1).sum()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "models": {k: agg(runs[k]) for k in ["a", "b", "c", "d", "e"]},
        "bootstrap_95ci": boot,
    }
    (OUT_DIR / "local_features_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for k, lbl in [
        ("a", "(a) Connectivity only (RF)"),
        ("b", "(b) fALFF + ReHo only (RF, 380)"),
        ("c", "(c) 50/50 Avg (a + b)"),
        ("d", "(d) Phenotype only (L2 LR C=1)"),
        ("e", "(e) 50/50 Avg (c + d)"),
    ]:
        mv = summary["models"][k]
        print(f"{lbl:34s} | AUC={mv['roc_auc']['mean']:.4f}±{mv['roc_auc']['std']:.4f} | Acc={mv['accuracy']['mean']:.4f} | BalAcc={mv['balanced_accuracy']['mean']:.4f} | Sens={mv['sensitivity']['mean']:.4f} | Spec={mv['specificity']['mean']:.4f}")
    print("Bootstrap:", json.dumps(boot, indent=2))


if __name__ == "__main__":
    main()
