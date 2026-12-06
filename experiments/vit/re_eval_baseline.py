"""Read-only re-evaluation of existing NeuroADHD baseline & locked models."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT / "NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv"
FEATS_PATH = ROOT / "NeuroADHD/data/adhd200/features/cc200/cc200_connectivity_features.csv"
BENCH_RUN = ROOT / "NeuroADHD_ModelBenchmark/runs/full_benchmark_01"
LOCKED_DIR = ROOT / "NeuroADHD_ModelBenchmark/results/final_locked"
LOCKED_RUN_PIPE = ROOT / "NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/preprocessing_pipeline.joblib"
LOCKED_RUN_MODEL = ROOT / "NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/models/random_forest/model.joblib"


def eval_split(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    splits = pd.read_csv(SPLITS_PATH)
    feats = pd.read_csv(FEATS_PATH)
    roi_cols = [c for c in feats.columns if c.startswith("ROI_")]
    merged = splits.merge(feats[["subject_id"] + roi_cols], on="subject_id", how="inner")
    assert len(merged) == 153, f"Expected 153 rows, got {len(merged)}"

    val_df = merged[merged["partition"] == "validation"].reset_index(drop=True)
    test_df = merged[merged["partition"] == "test"].reset_index(drop=True)
    X_val = val_df[roi_cols].to_numpy(dtype=np.float64)
    y_val = val_df["diagnosis"].to_numpy(dtype=int)
    X_test = test_df[roi_cols].to_numpy(dtype=np.float64)
    y_test = test_df["diagnosis"].to_numpy(dtype=int)

    results = []

    # 1. Re-evaluate full_benchmark_01 validation models (trained on N=114, evaluated on NeuroIMAGE N=19)
    pipe_fb = joblib.load(BENCH_RUN / "preprocessing_pipeline.joblib") if (BENCH_RUN / "preprocessing_pipeline.joblib").exists() else None
    if pipe_fb is None:
        # Check inside each model directory or run_report
        pass

    for model_dir in sorted((BENCH_RUN / "models").iterdir()):
        if not model_dir.is_dir():
            continue
        m_file = model_dir / "model.joblib"
        p_file = model_dir / "preprocessing_pipeline.joblib"
        if not m_file.exists():
            continue
        clf = joblib.load(m_file)
        X_v_in = joblib.load(p_file).transform(X_val) if p_file.exists() else (pipe_fb.transform(X_val) if pipe_fb is not None else X_val)
        # Fallback: check if model itself is a sklearn Pipeline
        t0 = time.perf_counter()
        for _ in range(20):
            y_prob = clf.predict_proba(X_v_in)[:, 1]
        lat_ms = (time.perf_counter() - t0) / 20.0 * 1000.0 / len(y_val)
        y_pred = (y_prob >= 0.5).astype(int)
        m = eval_split(y_val, y_pred, y_prob)
        results.append({
            "name": f"full_benchmark_01/{model_dir.name}",
            "split": "val (NeuroIMAGE N=19)",
            "size_kb": round(m_file.stat().st_size / 1024, 2),
            "latency_ms_per_subj": round(lat_ms, 4),
            **m,
        })

    # 2. Re-evaluate locked Balanced RF on Validation (train=114 -> val=19) if present
    if LOCKED_RUN_MODEL.exists() and LOCKED_RUN_PIPE.exists():
        p_val = joblib.load(LOCKED_RUN_PIPE)
        m_val = joblib.load(LOCKED_RUN_MODEL)
        Xv_sel = p_val.transform(X_val)
        t0 = time.perf_counter()
        for _ in range(20):
            vp = m_val.predict_proba(Xv_sel)[:, 1]
        lat_ms = (time.perf_counter() - t0) / 20.0 * 1000.0 / len(y_val)
        m = eval_split(y_val, (vp >= 0.5).astype(int), vp)
        results.append({
            "name": "locked_balanced_rf (val checkpoint)",
            "split": "val (NeuroIMAGE N=19)",
            "size_kb": round((LOCKED_RUN_MODEL.stat().st_size + LOCKED_RUN_PIPE.stat().st_size) / 1024, 2),
            "latency_ms_per_subj": round(lat_ms, 4),
            **m,
        })

    # 3. Re-evaluate final_locked Balanced RF (refit 133 -> test Peking_2 N=20)
    p_lock = joblib.load(LOCKED_DIR / "final_preprocessing_pipeline.joblib")
    m_lock = joblib.load(LOCKED_DIR / "final_model.joblib")
    Xt_sel = p_lock.transform(X_test)
    t0 = time.perf_counter()
    for _ in range(50):
        tp = m_lock.predict_proba(Xt_sel)[:, 1]
    lat_ms = (time.perf_counter() - t0) / 50.0 * 1000.0 / len(y_test)
    mt = eval_split(y_test, (tp >= 0.5).astype(int), tp)
    results.append({
        "name": "final_locked_balanced_rf",
        "split": "test (Peking_2 N=20)",
        "size_kb": round(((LOCKED_DIR / "final_model.joblib").stat().st_size + (LOCKED_DIR / "final_preprocessing_pipeline.joblib").stat().st_size) / 1024, 2),
        "latency_ms_per_subj": round(lat_ms, 4),
        **mt,
    })

    out_path = Path(__file__).resolve().parent / "baseline_reeval.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for r in results:
        print(
            f"{r['name']:36s} | {r['split']:22s} | Acc={r['accuracy']:.4f} | BalAcc={r['balanced_accuracy']:.4f} | "
            f"AUC={r['roc_auc']:.4f} | F1={r['f1']:.4f} | CM={r['cm']} | {r['size_kb']} KB | {r['latency_ms_per_subj']:.4f} ms"
        )


if __name__ == "__main__":
    main()
