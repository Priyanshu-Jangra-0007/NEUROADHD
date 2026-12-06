"""Read-only data loading, zero-leakage preprocessing, and 2D/ROI-token encoding."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT / "NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv"
FEATS_PATH = ROOT / "NeuroADHD/data/adhd200/features/cc200/cc200_connectivity_features.csv"

N_ROIS = 200
TRIU_I, TRIU_J = np.triu_indices(N_ROIS, k=1)


def load_study1_data() -> Tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return dev_df (133 train+val across 7 sites), test_df (20 Peking_2), and ROI edge columns."""
    splits = pd.read_csv(SPLITS_PATH)
    feats = pd.read_csv(FEATS_PATH)
    roi_cols = [c for c in feats.columns if c.startswith("ROI_")]
    assert len(roi_cols) == 19_900, f"Expected 19900 ROI cols, got {len(roi_cols)}"
    merged = splits.merge(feats[["subject_id"] + roi_cols], on="subject_id", how="inner")
    assert len(merged) == 153, f"Expected 153 subjects, got {len(merged)}"
    dev_df = merged[merged["partition"].isin(["train", "validation"])].reset_index(drop=True)
    test_df = merged[merged["partition"] == "test"].reset_index(drop=True)
    assert len(dev_df) == 133 and len(test_df) == 20
    return dev_df, test_df, roi_cols


def fit_standardizer(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mean/std strictly on training data (zero leakage)."""
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply training mean/std and fill any NaN with 0.0."""
    Z = (X.astype(np.float32) - mean) / std
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def vec_to_symmetric_matrix(Z_vec: np.ndarray) -> np.ndarray:
    """Reconstruct (N, 200, 200) symmetric connectomes with zero diagonal."""
    n = Z_vec.shape[0]
    mats = np.zeros((n, N_ROIS, N_ROIS), dtype=np.float32)
    mats[:, TRIU_I, TRIU_J] = Z_vec
    mats[:, TRIU_J, TRIU_I] = Z_vec
    return mats


def encode_signed_3ch_padded(Z_vec: np.ndarray) -> np.ndarray:
    """Zero-pad 200x200 to 224x224 (no bilinear resize) with 3 signed channels: (raw, pos, neg)."""
    mats = vec_to_symmetric_matrix(Z_vec)  # (N, 200, 200)
    ch0 = mats
    ch1 = np.maximum(0.0, mats)
    ch2 = np.maximum(0.0, -mats)
    stacked = np.stack([ch0, ch1, ch2], axis=1)  # (N, 3, 200, 200)
    # Zero-pad 12 px on each side -> (N, 3, 224, 224)
    padded = np.pad(stacked, ((0, 0), (0, 0), (12, 12), (12, 12)), mode="constant", constant_values=0.0)
    return padded.astype(np.float32)
