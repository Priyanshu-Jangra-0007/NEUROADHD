"""Lock external manifest, freeze IQ models on N=564, and evaluate ONCE on N=163 external subjects.

Strictly follows experiments/iq/FREEZE_SPEC.md:
- Stage 1: Confirm exclusion split for 163 external subjects, write external_manifest.csv, report SHA-256.
- Stage 2: Fit frozen model (b) and (a) once on N=564 Study 2 subjects, set tau_frozen via site-grouped
  inner LeaveOneGroupOut CV on those 564, save models + tau + SHA-256 BEFORE loading any external labels.
- Stage 3: Score the 161 subjects with Full4 IQ using model (b) (and model (a) AUC on same 161),
  and report the 2 NYU subjects without IQ separately using untested fallback (a). Run ONCE.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut

from run_iq_experiment import (
    best_threshold_bal_acc,
    harmonize_handedness,
    load_study2_data,
    make_lr_pipe,
)

ROOT = Path("/Users/apple/Documents/Codex/2026-09-29/down")
OUT_DIR = Path(__file__).resolve().parent
SITE_NAMES = {1: "Peking", 3: "KKI", 5: "NYU", 6: "OHSU"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_auc_ci(y_true: np.ndarray, p_b: np.ndarray, p_a: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    auc_b, auc_a, delta = [], [], []
    for _ in range(n_boot):
        b_idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        yt = y_true[b_idx]
        ab = roc_auc_score(yt, p_b[b_idx])
        aa = roc_auc_score(yt, p_a[b_idx])
        auc_b.append(ab)
        auc_a.append(aa)
        delta.append(ab - aa)
    return {
        "b_ci95": [float(np.percentile(auc_b, 2.5)), float(np.percentile(auc_b, 97.5))],
        "b_frac_gt_050": float(np.mean(np.array(auc_b) > 0.5)),
        "a_ci95": [float(np.percentile(auc_a, 2.5)), float(np.percentile(auc_a, 97.5))],
        "a_frac_gt_050": float(np.mean(np.array(auc_a) > 0.5)),
        "b_minus_a_mean": float(np.mean(delta)),
        "b_minus_a_ci95": [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))],
        "b_minus_a_frac_gt_0": float(np.mean(np.array(delta) > 0)),
    }


def metrics_block(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> dict:
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    maj_acc = float(max(np.mean(y_true == 0), np.mean(y_true == 1)))
    return {
        "n": int(len(y_true)),
        "n_tdc": int(np.sum(y_true == 0)),
        "n_adhd": int(np.sum(y_true == 1)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "majority_baseline_acc": maj_acc,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def stage1_lock_manifest() -> Dict[str, dict]:
    pheno = pd.read_csv(ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv", sep="\t", dtype=str)
    pheno["sid7"] = pheno["ScanDir ID"].astype(str).str.strip().str.zfill(7)
    pheno["site_id"] = pd.to_numeric(pheno["Site"], errors="coerce")

    z = np.load(ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz", allow_pickle=True)
    sids_620 = set(str(s).strip().zfill(7) for s in z["subject_ids"])
    sids_564 = set(str(s).strip().zfill(7) for s in z["subject_ids"][z["exclude_primary_050"] == 0])

    df_s1 = pd.read_csv(ROOT / "NeuroADHD/data/adhd200/features/cc200/cc200_connectivity_features.csv")
    sids_153 = set(str(s).strip().zfill(7) for s in df_s1["subject_id"])

    tar_sids = set()
    with tarfile.open(ROOT / "NeuroADHD/data/athena/staging/ADHD200_CC200_TCs_filtfix.tar.gz", "r:gz") as tf:
        for m in tf.getmembers():
            for part in m.name.split("/"):
                if part.isdigit() and len(part) >= 5:
                    tar_sids.add(part.zfill(7))

    test_sids = set()
    with tarfile.open(ROOT / "NeuroADHD/data/athena/staging/falff_testRelease.tar", "r:") as tf:
        for m in tf.getmembers():
            for part in m.name.split("/"):
                if part.isdigit() and len(part) >= 5:
                    test_sids.add(part.zfill(7))

    used = sids_564 | sids_153
    ext = pheno[
        (~pheno["sid7"].isin(used))
        & (pheno["site_id"].isin([1, 3, 5, 6]))
        & (pheno["DX"].str.strip().isin(["0", "1", "2", "3"]))
    ].copy()
    assert len(ext) == 163, f"Expected 163 external subjects, got {len(ext)}"
    assert len(set(ext["sid7"]) & used) == 0

    iq_num = pd.to_numeric(ext["Full4 IQ"], errors="coerce")
    iq_num = iq_num.where(iq_num != -999.0, np.nan)
    ext["has_IQ"] = iq_num.notna().astype(int)
    ext["site_name"] = ext["site_id"].map(SITE_NAMES)
    ext["diagnosis"] = np.where(ext["DX"].str.strip() == "0", 0, 1)

    # Confirm exclusion split by site
    split_summary = {}
    for sname in ["KKI", "NYU", "OHSU", "Peking"]:
        sub = ext[ext["site_name"] == sname]
        in_620 = sub["sid7"].isin(sids_620)
        in_tar = sub["sid7"].isin(tar_sids)
        in_test = sub["sid7"].isin(test_sids)
        n_motion = int(in_620.sum())
        n_missing_qc = int((in_tar & ~in_620).sum())
        n_test_rel = int((~in_tar & in_test).sum())
        assert n_motion + n_missing_qc + n_test_rel == len(sub)
        split_summary[sname] = {
            "total": int(len(sub)),
            "test_release_only": n_test_rel,
            "motion_qc": n_motion,
            "missing_qc": n_missing_qc,
        }

    manifest_df = ext[["sid7", "site_name", "diagnosis", "has_IQ"]].rename(
        columns={"sid7": "ID", "site_name": "site"}
    ).sort_values(["site", "ID"]).reset_index(drop=True)
    manifest_path = OUT_DIR / "external_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    manifest_sha = sha256_file(manifest_path)

    print("=== STAGE 1: LOCKED EXTERNAL MANIFEST ===")
    print("Exclusion split for 163 external subjects (from Study 2 N=564):")
    for sname, vals in split_summary.items():
        print(f"  {sname:8s}: N={vals['total']:2d} | Test Release only={vals['test_release_only']:2d} | Motion QC={vals['motion_qc']:2d} | Missing QC={vals['missing_qc']:2d}")
    print(f"Manifest written: {manifest_path} ({len(manifest_df)} rows)")
    print(f"Manifest SHA-256: {manifest_sha}")
    return {"split_summary": split_summary, "manifest_sha256": manifest_sha}


def stage2_freeze_models_on_564() -> dict:
    X_a, X_b, _, y, sites = load_study2_data()
    logo = LeaveOneGroupOut()

    oof_b = np.zeros(len(y), dtype=np.float64)
    oof_a = np.zeros(len(y), dtype=np.float64)
    for tr, va in logo.split(X_b, y, sites):
        mb = make_lr_pipe()
        mb.fit(X_b[tr], y[tr])
        oof_b[va] = mb.predict_proba(X_b[va])[:, 1]

        ma = make_lr_pipe()
        ma.fit(X_a[tr], y[tr])
        oof_a[va] = ma.predict_proba(X_a[va])[:, 1]

    tau_b = best_threshold_bal_acc(y, oof_b)
    tau_a = best_threshold_bal_acc(y, oof_a)

    frozen_b = make_lr_pipe()
    frozen_b.fit(X_b, y)

    frozen_a = make_lr_pipe()
    frozen_a.fit(X_a, y)

    model_path = OUT_DIR / "frozen_iq_models.joblib"
    joblib.dump({"model_b": frozen_b, "tau_b": tau_b, "model_a": frozen_a, "tau_a": tau_a}, model_path)
    model_sha = sha256_file(model_path)

    meta = {
        "train_n": int(len(y)),
        "tau_b_frozen": float(tau_b),
        "tau_a_frozen": float(tau_a),
        "model_joblib_sha256": model_sha,
    }
    meta_path = OUT_DIR / "frozen_model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== STAGE 2: FROZEN MODELS SAVED (BEFORE EXTERNAL EVALUATION) ===")
    print(f"tau_b_frozen (564 inner LOGO CV): {tau_b:.4f}")
    print(f"tau_a_frozen (564 inner LOGO CV): {tau_a:.4f}")
    print(f"Saved: {model_path}")
    print(f"Model bundle SHA-256: {model_sha}")
    return meta


def stage3_evaluate_once(stage1_info: dict, stage2_info: dict) -> dict:
    manifest_df = pd.read_csv(OUT_DIR / "external_manifest.csv", dtype={"ID": str})
    bundle = joblib.load(OUT_DIR / "frozen_iq_models.joblib")
    model_b, tau_b = bundle["model_b"], float(bundle["tau_b"])
    model_a, tau_a = bundle["model_a"], float(bundle["tau_a"])

    pheno = pd.read_csv(ROOT / "NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv", sep="\t", dtype=str)
    pheno["ID"] = pheno["ScanDir ID"].astype(str).str.strip().str.zfill(7)
    pheno["age_num"] = pd.to_numeric(pheno["Age"], errors="coerce").replace(-999.0, np.nan)
    pheno["sex_num"] = pd.to_numeric(pheno["Gender"], errors="coerce").replace(-999.0, np.nan)
    pheno["hand_num"] = harmonize_handedness(pheno["Handedness"])
    pheno["iq_num"] = pd.to_numeric(pheno["Full4 IQ"], errors="coerce").replace(-999.0, np.nan)
    pheno["missing_iq"] = pheno["iq_num"].isna().astype(np.float64)

    df = manifest_df.merge(
        pheno[["ID", "age_num", "sex_num", "hand_num", "iq_num", "missing_iq"]].drop_duplicates("ID"),
        on="ID",
        how="left",
    )
    assert len(df) == 163

    df_iq = df[df["has_IQ"] == 1].copy().reset_index(drop=True)
    df_no = df[df["has_IQ"] == 0].copy().reset_index(drop=True)
    assert len(df_iq) == 161 and len(df_no) == 2

    X_b_161 = df_iq[["age_num", "sex_num", "hand_num", "iq_num", "missing_iq"]].to_numpy(dtype=np.float64)
    X_a_161 = df_iq[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    y_161 = df_iq["diagnosis"].to_numpy(dtype=int)

    prob_b_161 = model_b.predict_proba(X_b_161)[:, 1]
    prob_a_161 = model_a.predict_proba(X_a_161)[:, 1]

    headline_b = metrics_block(y_161, prob_b_161, tau_b)
    headline_a = metrics_block(y_161, prob_a_161, tau_a)
    boot = bootstrap_auc_ci(y_161, prob_b_161, prob_a_161, n_boot=2000, seed=42)

    per_site = {}
    for sname in ["KKI", "NYU", "OHSU", "Peking"]:
        m = (df_iq["site"] == sname).to_numpy()
        per_site[sname] = {
            "model_b": metrics_block(y_161[m], prob_b_161[m], tau_b),
            "model_a_auc": float(roc_auc_score(y_161[m], prob_a_161[m])),
        }

    # Untested fallback (a) on the 2 without IQ
    X_a_2 = df_no[["age_num", "sex_num", "hand_num"]].to_numpy(dtype=np.float64)
    prob_a_2 = model_a.predict_proba(X_a_2)[:, 1]
    pred_a_2 = (prob_a_2 >= tau_a).astype(int)
    fallback_2 = [
        {
            "ID": str(df_no.loc[i, "ID"]),
            "site": str(df_no.loc[i, "site"]),
            "diagnosis": int(df_no.loc[i, "diagnosis"]),
            "prob_a": float(prob_a_2[i]),
            "pred_a": int(pred_a_2[i]),
            "correct": bool(int(pred_a_2[i]) == int(df_no.loc[i, "diagnosis"])),
        }
        for i in range(len(df_no))
    ]

    out = {
        "stage1_manifest": stage1_info,
        "stage2_frozen": stage2_info,
        "headline_161_with_iq": {
            "model_b": headline_b,
            "model_a": headline_a,
            "bootstrap_2000": boot,
            "per_site": per_site,
        },
        "fallback_2_without_iq_untested": fallback_2,
    }
    res_path = OUT_DIR / "external_eval_results.json"
    res_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== STAGE 3: SINGLE EXTERNAL EVALUATION (N=161 WITH IQ) ===")
    print(f"Model (b) N=161 (TDC={headline_b['n_tdc']}, ADHD={headline_b['n_adhd']}, tau={tau_b}):")
    print(f"  ROC-AUC:           {headline_b['roc_auc']:.4f} (95% CI [{boot['b_ci95'][0]:.4f}, {boot['b_ci95'][1]:.4f}])")
    print(f"  Accuracy:          {headline_b['accuracy']:.4f} (majority baseline: {headline_b['majority_baseline_acc']:.4f})")
    print(f"  Balanced Accuracy: {headline_b['balanced_accuracy']:.4f}")
    print(f"  Sensitivity:       {headline_b['sensitivity']:.4f}")
    print(f"  Specificity:       {headline_b['specificity']:.4f}")
    print(f"  Confusion Matrix:  {headline_b['cm']}")
    print(f"Model (a) on same 161:")
    print(f"  ROC-AUC:           {headline_a['roc_auc']:.4f} (95% CI [{boot['a_ci95'][0]:.4f}, {boot['a_ci95'][1]:.4f}])")
    print(f"  Delta AUC (b - a): {boot['b_minus_a_mean']:+.4f} (95% CI [{boot['b_minus_a_ci95'][0]:+.4f}, {boot['b_minus_a_ci95'][1]:+.4f}], P>0={boot['b_minus_a_frac_gt_0']:.3f})")
    print("\nPer-site (N=161 with IQ):")
    for sname, sres in per_site.items():
        mb = sres["model_b"]
        print(f"  {sname:6s} (N={mb['n']:2d}, TDC={mb['n_tdc']:2d}, ADHD={mb['n_adhd']:2d}): AUC_b={mb['roc_auc']:.4f}, AUC_a={sres['model_a_auc']:.4f}, Acc={mb['accuracy']:.4f} (Maj={mb['majority_baseline_acc']:.4f}), BalAcc={mb['balanced_accuracy']:.4f}, Sens={mb['sensitivity']:.4f}, Spec={mb['specificity']:.4f}")
    print("\nSeparate untested fallback (a) on 2 NYU subjects without IQ (excluded from headline):")
    for r in fallback_2:
        print(f"  ID={r['ID']} ({r['site']}): true={r['diagnosis']}, prob_a={r['prob_a']:.4f}, pred_a={r['pred_a']} (tau_a={tau_a}), correct={r['correct']}")
    print(f"\nSaved results to: {res_path}")
    return out


if __name__ == "__main__":
    s1 = stage1_lock_manifest()
    s2 = stage2_freeze_models_on_564()
    stage3_evaluate_once(s1, s2)
