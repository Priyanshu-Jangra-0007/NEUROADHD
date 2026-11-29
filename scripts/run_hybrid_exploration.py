#!/usr/bin/env python3
"""
Exploratory Hybrid & Class-Balanced Modeling Runner (Nested LOIO, Guarded).

Implements the pre-declared protocol in docs/exploratory/HYBRID_PLAN.md:
- Strictly exploratory (NYU is unsealed; Study 2 and Study 2b outcomes are known).
- Reuses label-free Athena CC200 cache and helpers from scripts/run_exploratory.py
  without modifying any frozen exploratory script.
- Double-guarded: refuses to read any diagnostic label unless BOTH
    1) --execute-real is passed on CLI, AND
    2) Git tag 'hybrid-frozen' exists on an ancestor of HEAD.
- Nested 5-fold outer LOIO x 4-fold inner LOIO: inner OOF selects configuration,
  stacking weights, and decision threshold; all scalers/PCA/ANOVA/SMOTE/meta-learners
  fit strictly inside training folds (never on held-out folds).
- NEVER prints subject IDs. Prints ONLY progress counters on stdout.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import re
import resource
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import warnings

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from neuroCombat import neuroCombat
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from scripts.run_exploratory import (
    CohortData,
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_RANDOM_STATE,
    LabelFreeInputs,
    _apply_ols_motion_residualization,
    _fast_binary_roc_auc,
    _fast_geometric_mean,
    _fit_ols_motion_residualization,
    _map_eigenvalues,
    _project_covariances_to_tangent,
    _select_k100_indices,
    build_cohorts,
    enforce_exploratory_guards,
    load_label_free_inputs,
    load_labels_last,
    paired_bootstrap_auc_diff,
    precompute_subject_covariances,
    run_preflight,
    stratified_bootstrap_ci,
    write_results_once,
)

REQUIRED_FREEZE_TAG = "hybrid-frozen"
DEFAULT_FREEZE_PROPOSAL_PATH = Path("docs/exploratory/HYBRID_FREEZE_PROPOSAL.md")
FROZEN_ARTIFACT_PATHS: Tuple[str, ...] = (
    "docs/exploratory/HYBRID_PLAN.md",
    "scripts/run_hybrid_exploration.py",
    "tests/test_run_hybrid_exploration.py",
)
MAX_RESAMPLING_DIM = 500
STRICT_FD_CUTOFF_MM = 0.20
THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 91), 4)
HISTORICAL_STUDY2B_REFERENCE: Dict[str, Any] = {
    "label": "Historical Study 2b reference only (not used for baseline comparisons)",
    "study2b_n564_motion_age_sex_auc_display": "0.649",
    "study2b_n564_motion_age_sex_auc": 0.6487,
    "study2b_n564_majority_acc_display": "56.9%",
}

# Explicit fixed budget: 32 base configurations (24 core + 8 site/motion declared extensions) + 6 hybrid ensembles (<= 6).
BASE_CONFIGS: List[Tuple[str, str, str, str]] = [
    ("HYB_01", "graph_deg", "l2_lr", "class_weight"),
    ("HYB_02", "graph_deg", "rf", "smote"),
    ("HYB_03", "graph_deg", "hgb", "none"),
    ("HYB_04", "graph_deg", "enet_lr", "rus"),
    ("HYB_05", "pca_30", "l2_lr", "none"),
    ("HYB_06", "pca_30", "l2_lr", "smote"),
    ("HYB_07", "pca_30", "enet_lr", "borderline_smote"),
    ("HYB_08", "pca_30", "linear_svm", "class_weight"),
    ("HYB_09", "pca_60", "et", "adasyn"),
    ("HYB_10", "pca_60", "hgb", "class_weight"),
    ("HYB_11", "pearson_k100", "rf", "class_weight"),
    ("HYB_12", "pearson_k100", "l2_lr", "class_weight"),
    ("HYB_13", "pearson_k100", "enet_lr", "smote"),
    ("HYB_14", "pearson_k100", "linear_svm", "borderline_smote"),
    ("HYB_15", "pearson_k100", "et", "rus"),
    ("HYB_16", "pearson_k100", "hgb", "smote"),
    ("HYB_17", "tangent_k100", "l2_lr", "class_weight"),
    ("HYB_18", "tangent_k100", "enet_lr", "smote"),
    ("HYB_19", "tangent_k100", "linear_svm", "class_weight"),
    ("HYB_20", "tangent_k100", "et", "borderline_smote"),
    ("HYB_21", "resid_k100", "rf", "class_weight"),
    ("HYB_22", "resid_k100", "l2_lr", "class_weight"),
    ("HYB_23", "resid_k100", "hgb", "adasyn"),
    ("HYB_24", "resid_k100", "linear_svm", "rus"),
    # Declared site-harmonization (ComBat with age+sex protected) & motion-handling variants:
    ("HYB_25", "combat_k100", "l2_lr", "class_weight"),
    ("HYB_26", "combat_pca30", "l2_lr", "smote"),
    ("HYB_27", "combat_k100", "rf", "class_weight"),
    ("HYB_28", "strict_fd_020_pearson_k100", "rf", "class_weight"),
    ("HYB_29", "strict_fd_020_resid_k100", "l2_lr", "class_weight"),
    ("HYB_30", "pearson_k100_plus_motion", "l2_lr", "class_weight"),
    ("HYB_31", "graph_deg_plus_motion", "l2_lr", "class_weight"),
    ("HYB_32", "combat_plus_motion", "l2_lr", "class_weight"),
]

ENSEMBLE_CONFIGS: List[Tuple[str, str, bool]] = [
    # (ens_id, ens_kind, uses_covariates)
    ("ENS_01", "soft_vote_diverse", False),
    ("ENS_02", "soft_vote_top3_inner", False),
    ("ENS_03", "stacking_conn_only", False),
    ("ENS_04", "late_fusion_best_conn_cov", True),
    ("ENS_05", "stacking_with_combined_cov", True),
    ("ENS_06", "stacking_with_separate_cov_top3", True),
]

DIVERSE_CONN_IDS: Tuple[str, ...] = ("HYB_01", "HYB_06", "HYB_11", "HYB_17", "HYB_21")
STACK_CONN_IDS: Tuple[str, ...] = ("HYB_01", "HYB_06", "HYB_11", "HYB_14", "HYB_17", "HYB_21")

assert len(BASE_CONFIGS) <= 32, "Declared fixed budget: 32 base configurations"
assert len(ENSEMBLE_CONFIGS) <= 6, "Budget limit: <= 6 hybrid ensembles"


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def parse_freeze_proposal_hashes(proposal_path: Path) -> Dict[str, str]:
    """Parse expected SHA-256 digests for the three frozen artifacts from HYBRID_FREEZE_PROPOSAL.md."""
    if not proposal_path.exists():
        raise RuntimeError(f"Freeze proposal file not found: {proposal_path}")
    text = proposal_path.read_text(encoding="utf-8")
    parsed: Dict[str, str] = {}
    row_re = re.compile(r"`([^`]+)`[^|\n]*\|\s*`([0-9a-fA-F]{64})`")
    for line in text.splitlines():
        m = row_re.search(line)
        if m:
            rel_path, digest = m.group(1).strip(), m.group(2).strip().lower()
            if rel_path in FROZEN_ARTIFACT_PATHS:
                if rel_path in parsed and parsed[rel_path] != digest:
                    raise RuntimeError(
                        f"Conflicting SHA-256 entries for {rel_path} in {proposal_path}"
                    )
                parsed[rel_path] = digest
    missing = [p for p in FROZEN_ARTIFACT_PATHS if p not in parsed]
    if missing:
        raise RuntimeError(
            f"Missing SHA-256 checksum(s) in {proposal_path}: {', '.join(missing)}"
        )
    return parsed


def verify_freeze_proposal_hashes(
    proposal_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, str]:
    """Verify current files match SHA-256 checksums declared in HYBRID_FREEZE_PROPOSAL.md."""
    root = Path(repo_root) if repo_root is not None else Path(_REPO_ROOT)
    prop = Path(proposal_path) if proposal_path is not None else DEFAULT_FREEZE_PROPOSAL_PATH
    if not prop.is_absolute():
        prop = root / prop
    expected = parse_freeze_proposal_hashes(prop)
    for rel_path in FROZEN_ARTIFACT_PATHS:
        target = root / rel_path
        if not target.exists():
            raise RuntimeError(f"Frozen artifact missing for hash verification: {target}")
        actual = compute_file_sha256(target)
        if actual != expected[rel_path]:
            raise RuntimeError(
                f"SHA-256 checksum mismatch for {rel_path}: "
                f"expected {expected[rel_path]}, got {actual}. "
                "Refusing to run --execute-real until frozen hashes match HYBRID_FREEZE_PROPOSAL.md."
            )
    return expected


def check_hybrid_freeze_tag(repo_root: Optional[Path] = None) -> bool:
    """Return True iff 'hybrid-frozen' exists and is an ancestor of HEAD."""
    try:
        enforce_exploratory_guards(
            execute_real=True, tag_name=REQUIRED_FREEZE_TAG, repo_root=repo_root
        )
        return True
    except RuntimeError:
        return False


def enforce_hybrid_guards(
    execute_real: bool,
    tag_name: str = REQUIRED_FREEZE_TAG,
    repo_root: Optional[Path] = None,
    proposal_path: Optional[Path] = None,
    verify_hashes: bool = True,
) -> None:
    """Refuse label access unless --execute-real, 'hybrid-frozen' tag, and SHA-256 checksums pass."""
    enforce_exploratory_guards(
        execute_real=execute_real, tag_name=tag_name, repo_root=repo_root
    )
    if verify_hashes:
        verify_freeze_proposal_hashes(proposal_path=proposal_path, repo_root=repo_root)


def compute_graph_node_degrees(pearson_z_edges: np.ndarray) -> np.ndarray:
    """
    Compute signed weighted nodal degree (mean Fisher-z edge weight per ROI)
    strictly without label access.
    Input shape: (N, K*(K-1)//2) -> Output shape: (N, K).
    """
    n_subj, n_edges = pearson_z_edges.shape
    k = int(round((1.0 + math.sqrt(1.0 + 8.0 * n_edges)) / 2.0))
    if k * (k - 1) // 2 != n_edges:
        raise ValueError(f"Edge count {n_edges} is not a valid K*(K-1)/2 triangle")
    triu_i, triu_j = np.triu_indices(k, k=1)
    deg = np.zeros((n_subj, k), dtype=np.float64)
    np.add.at(deg.T, triu_i, pearson_z_edges.T)
    np.add.at(deg.T, triu_j, pearson_z_edges.T)
    return deg / float(max(1, k - 1))


def _audit_row_id_column(
    stage: str,
    X: np.ndarray,
    row_ids: Optional[np.ndarray],
    hook: Optional[Callable[[str, np.ndarray], None]],
) -> None:
    """Pass a unique row-ID column alongside X to an optional verification hook without altering training math."""
    if hook is None or row_ids is None:
        return
    X_arr = np.asarray(X, dtype=np.float64)
    rid_arr = np.asarray(row_ids, dtype=np.float64).reshape(-1, 1)
    if len(X_arr) != len(rid_arr):
        raise ValueError(f"Row-ID length mismatch at {stage}: {len(X_arr)} vs {len(rid_arr)}")
    hook(stage, np.hstack([X_arr, rid_arr]))


def apply_training_balancing(
    X_train: np.ndarray,
    y_train: np.ndarray,
    balancing_mode: str,
    seed: int = DEFAULT_RANDOM_STATE,
    trace: Optional[Dict[str, Any]] = None,
    row_ids_tr: Optional[np.ndarray] = None,
    row_audit_hook: Optional[Callable[[str, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply resampling ONLY on post-dimension-reduction training arrays.
    Never called on held-out data or raw 17,955-edge connectivity vectors.
    """
    if balancing_mode in {"none", "class_weight"}:
        _audit_row_id_column(f"resampler_passthrough:{balancing_mode}", X_train, row_ids_tr, row_audit_hook)
        return X_train, y_train

    if X_train.shape[1] > MAX_RESAMPLING_DIM:
        raise ValueError(
            f"Refusing resampling on high-dimensional input ({X_train.shape[1]} > {MAX_RESAMPLING_DIM})"
        )

    _audit_row_id_column(f"resampler_in:{balancing_mode}", X_train, row_ids_tr, row_audit_hook)
    counts = np.bincount(y_train.astype(np.int64), minlength=2)
    min_cnt = int(np.min(counts))
    if min_cnt <= 1 or counts[0] == counts[1]:
        return X_train, y_train

    k_neighbors = min(5, max(1, min_cnt - 1))
    if balancing_mode == "smote":
        sampler = SMOTE(k_neighbors=k_neighbors, random_state=seed)
    elif balancing_mode == "borderline_smote":
        sampler = BorderlineSMOTE(k_neighbors=k_neighbors, random_state=seed)
    elif balancing_mode == "adasyn":
        sampler = ADASYN(n_neighbors=k_neighbors, random_state=seed)
    elif balancing_mode == "rus":
        sampler = RandomUnderSampler(random_state=seed)
    else:
        raise ValueError(f"Unknown balancing mode: {balancing_mode}")

    try:
        X_res, y_res = sampler.fit_resample(X_train, y_train)
    except ValueError as exc:
        if balancing_mode == "adasyn" and "No samples will be generated" in str(exc):
            X_res, y_res = X_train, y_train
        else:
            raise

    if row_ids_tr is not None and row_audit_hook is not None:
        if balancing_mode == "rus" and hasattr(sampler, "sample_indices_"):
            res_rids = np.asarray(row_ids_tr)[sampler.sample_indices_]
            _audit_row_id_column(f"resampler_out:{balancing_mode}", X_res, res_rids, row_audit_hook)
        else:
            # Oversamplers preserve original rows in [:len(X_train)]
            _audit_row_id_column(
                f"resampler_out:{balancing_mode}",
                X_res[: len(X_train)],
                row_ids_tr,
                row_audit_hook,
            )

    if trace is not None:
        trace["resampled_shape"] = X_res.shape
        trace["resampled_counts"] = tuple(int(c) for c in np.bincount(y_res.astype(np.int64), minlength=2))
        trace["resampled_X_copy"] = np.array(X_res, copy=True)
        trace["resampled_y_copy"] = np.array(y_res, copy=True)
    return X_res, y_res


def build_hybrid_learner(
    learner_name: str,
    use_class_weight: bool,
    y_train_min_class_count: int,
    seed: int = DEFAULT_RANDOM_STATE,
):
    """
    Instantiate one pre-declared learner wrapped with in-training StandardScaler
    (re-scaling after any SMOTE/RUS resampling) and consistent convergence budgets.
    """
    cw = "balanced" if use_class_weight else None
    if learner_name == "l2_lr":
        est = LogisticRegression(
            C=1.0,
            class_weight=cw,
            solver="lbfgs",
            max_iter=5000,
            tol=1e-4,
            random_state=seed,
        )
    elif learner_name == "enet_lr":
        est = LogisticRegression(
            C=1.0,
            l1_ratio=0.5,
            class_weight=cw,
            solver="saga",
            max_iter=10000,
            tol=1e-3,
            random_state=seed,
        )
    elif learner_name == "linear_svm":
        cv_folds = max(2, min(3, int(y_train_min_class_count)))
        base_svc = LinearSVC(
            C=1.0,
            class_weight=cw,
            dual="auto",
            max_iter=20000,
            tol=1e-3,
            random_state=seed,
        )
        est = CalibratedClassifierCV(base_svc, method="sigmoid", cv=cv_folds)
    elif learner_name == "rf":
        est = RandomForestClassifier(
            n_estimators=50,
            max_depth=3,
            max_features="sqrt",
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
    elif learner_name == "et":
        est = ExtraTreesClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
    elif learner_name == "hgb":
        est = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=3,
            learning_rate=0.05,
            l2_regularization=1.0,
            class_weight=cw,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown learner name: {learner_name}")
    return make_pipeline(StandardScaler(), est)


def fit_predict_baseline(
    kind: str,
    motion_tr: np.ndarray,
    motion_te: np.ndarray,
    agesex_tr: np.ndarray,
    agesex_te: np.ndarray,
    y_tr: np.ndarray,
    seed: int = DEFAULT_RANDOM_STATE,
) -> np.ndarray:
    """Fit non-imaging baseline strictly on training split and return positive-class test probabilities."""
    if kind == "motion":
        X_tr, X_te = motion_tr, motion_te
    elif kind == "age_sex":
        X_tr, X_te = agesex_tr, agesex_te
    elif kind == "motion_age_sex":
        X_tr = np.hstack([motion_tr, agesex_tr])
        X_te = np.hstack([motion_te, agesex_te])
    else:
        raise ValueError(f"Unknown baseline kind: {kind}")

    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_te_i = imp.transform(X_te)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_i)
    X_te_s = scaler.transform(X_te_i)
    clf = LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed
    )
    clf.fit(X_tr_s, y_tr)
    return clf.predict_proba(X_te_s)[:, 1]


class InFoldCombatHarmonizer:
    """
    Site harmonization (ComBat via neuroCombat) fit strictly on training institutions
    with protected biological covariates (age, sex), applied to held-out data using
    training parameters only (never refit on held-out data).

    For held-out rows from a training batch, applies training-estimated batch parameters
    (gamma_star, delta_star). For an unseen institution in LOIO (batch not in training),
    no test-site batch shift is estimated or leaked; neutral batch parameters (gamma=0,
    delta=1) map features using strictly the training grand mean and pooled scale.
    """

    def __init__(self) -> None:
        self.estimates_: Optional[Dict[str, Any]] = None
        self.cov_imputer_: Optional[SimpleImputer] = None
        self.cov_scaler_: Optional[StandardScaler] = None
        self.cov_beta_: Optional[np.ndarray] = None
        self.cov_train_mean_mod_: Optional[np.ndarray] = None
        self.batches_: List[str] = []

    def fit_transform(
        self,
        X_tr: np.ndarray,
        inst_tr: np.ndarray,
        agesex_tr: np.ndarray,
    ) -> np.ndarray:
        """Fit ComBat strictly on training samples and return harmonized training matrix."""
        self.cov_imputer_ = SimpleImputer(strategy="median")
        as_tr = self.cov_imputer_.fit_transform(np.asarray(agesex_tr, dtype=np.float64))
        inst_str = [str(s) for s in inst_tr]
        df = pd.DataFrame(
            {
                "institution": inst_str,
                "age": as_tr[:, 0],
                "sex": np.round(as_tr[:, 1]).astype(np.int64),
            }
        )
        cat_cols = ["sex"] if len(np.unique(df["sex"])) >= 2 else []
        with redirect_stdout(io.StringIO()):
            res = neuroCombat(
                dat=np.asarray(X_tr, dtype=np.float64).T,
                covars=df,
                batch_col="institution",
                continuous_cols=["age"],
                categorical_cols=cat_cols if cat_cols else None,
            )
        self.estimates_ = res["estimates"]
        self.batches_ = [str(b) for b in self.estimates_["batches"]]

        # Fit protected covariate linear projection on training data for unseen-site transform
        self.cov_scaler_ = StandardScaler()
        cov_tr_s = self.cov_scaler_.fit_transform(as_tr)
        stand_mean_col = np.asarray(self.estimates_["stand.mean"], dtype=np.float64)[:, 0]
        X_centered = np.asarray(X_tr, dtype=np.float64) - stand_mean_col[None, :]
        design_tr = np.column_stack([np.ones(len(cov_tr_s)), cov_tr_s])
        self.cov_beta_, _, _, _ = np.linalg.lstsq(design_tr, X_centered, rcond=None)
        return np.asarray(res["data"], dtype=np.float64).T

    def transform(
        self,
        X_te: np.ndarray,
        inst_te: np.ndarray,
        agesex_te: np.ndarray,
    ) -> np.ndarray:
        """
        Apply fitted ComBat training parameters to held-out data without refitting.
        Known training batches receive (gamma_star, delta_star) adjustment preserving
        (age, sex); unseen batches receive neutral (gamma=0, delta=1) using training
        reference parameters only.
        """
        if self.estimates_ is None or self.cov_imputer_ is None or self.cov_scaler_ is None or self.cov_beta_ is None:
            raise RuntimeError("InFoldCombatHarmonizer must be fit before transform")

        est = self.estimates_
        X_in = np.asarray(X_te, dtype=np.float64)
        as_te = self.cov_imputer_.transform(np.asarray(agesex_te, dtype=np.float64))
        cov_te_s = self.cov_scaler_.transform(as_te)
        design_te = np.column_stack([np.ones(len(cov_te_s)), cov_te_s])

        stand_mean_col = np.asarray(est["stand.mean"], dtype=np.float64)[:, 0]
        var_pooled = np.asarray(est["var.pooled"], dtype=np.float64).reshape(-1)
        std_pooled = np.sqrt(np.maximum(var_pooled, 1e-12))
        gamma_star = np.asarray(est["gamma.star"], dtype=np.float64)
        delta_star = np.asarray(est["delta.star"], dtype=np.float64)
        batch_to_idx = {str(b): idx for idx, b in enumerate(self.batches_)}

        mod_te = design_te @ self.cov_beta_
        ref_center = stand_mean_col[None, :] + mod_te
        s_te = (X_in - ref_center) / std_pooled[None, :]

        out = np.empty_like(X_in)
        for row_i, s_name in enumerate(inst_te):
            b_idx = batch_to_idx.get(str(s_name))
            if b_idx is not None:
                s_adj = (s_te[row_i] - gamma_star[b_idx]) / np.sqrt(np.maximum(delta_star[b_idx], 1e-12))
                out[row_i] = s_adj * std_pooled + ref_center[row_i]
            else:
                # Unseen site in LOIO: neutral (gamma=0, delta=1) with zero test-site refit
                out[row_i] = s_te[row_i] * std_pooled + ref_center[row_i]
        return out


def extract_representation_for_split(
    rep_kind: str,
    X_edges_tr: np.ndarray,
    X_edges_te: np.ndarray,
    y_tr: np.ndarray,
    motion_tr: np.ndarray,
    motion_te: np.ndarray,
    graph_deg_tr: np.ndarray,
    graph_deg_te: np.ndarray,
    tangent_tr: Optional[np.ndarray] = None,
    tangent_te: Optional[np.ndarray] = None,
    inst_tr: Optional[np.ndarray] = None,
    inst_te: Optional[np.ndarray] = None,
    agesex_tr: Optional[np.ndarray] = None,
    agesex_te: Optional[np.ndarray] = None,
    combat_tr: Optional[np.ndarray] = None,
    combat_te: Optional[np.ndarray] = None,
    seed: int = DEFAULT_RANDOM_STATE,
    trace: Optional[Dict[str, Any]] = None,
    row_ids_tr: Optional[np.ndarray] = None,
    row_audit_hook: Optional[Callable[[str, np.ndarray], None]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute representation (X_tr_rep, X_te_rep) with ALL label-dependent and unsupervised
    transforms (scaling, PCA, OLS motion residualization, ComBat, ANOVA k=100) fit strictly on training rows.
    """
    if rep_kind in {"graph_deg", "graph_deg_plus_motion"}:
        _audit_row_id_column(f"scaler:{rep_kind}", graph_deg_tr, row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(graph_deg_tr)
        X_te_s = scaler.transform(graph_deg_te)
        if trace is not None:
            trace["graph_deg_scaler_mean"] = np.array(scaler.mean_, copy=True)
            trace["graph_deg_scaler_scale"] = np.array(scaler.scale_, copy=True)
        if rep_kind == "graph_deg_plus_motion":
            _audit_row_id_column(f"scaler:{rep_kind}_motion", motion_tr, row_ids_tr, row_audit_hook)
            m_sc = StandardScaler()
            X_tr_s = np.hstack([X_tr_s, m_sc.fit_transform(motion_tr)])
            X_te_s = np.hstack([X_te_s, m_sc.transform(motion_te)])
        return X_tr_s, X_te_s

    if rep_kind in {"pca_30", "pca_60"}:
        n_target = 30 if rep_kind == "pca_30" else 60
        n_comp = max(2, min(n_target, X_edges_tr.shape[0] - 1, X_edges_tr.shape[1]))
        _audit_row_id_column(f"scaler:{rep_kind}", X_edges_tr, row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_edges_tr)
        X_te_s = scaler.transform(X_edges_te)
        _audit_row_id_column(f"pca:{rep_kind}", X_tr_s, row_ids_tr, row_audit_hook)
        pca = PCA(n_components=n_comp, random_state=seed)
        X_tr_p = pca.fit_transform(X_tr_s)
        X_te_p = pca.transform(X_te_s)
        if trace is not None:
            trace[f"{rep_kind}_scaler_mean"] = np.array(scaler.mean_, copy=True)
            trace[f"{rep_kind}_scaler_scale"] = np.array(scaler.scale_, copy=True)
            trace[f"{rep_kind}_components"] = np.array(pca.components_, copy=True)
            trace[f"{rep_kind}_pca_mean"] = np.array(pca.mean_, copy=True)
        return X_tr_p, X_te_p

    if rep_kind in {"pearson_k100", "strict_fd_020_pearson_k100", "pearson_k100_plus_motion"}:
        _audit_row_id_column(f"feature_selection:{rep_kind}", X_edges_tr, row_ids_tr, row_audit_hook)
        indices = _select_k100_indices(X_edges_tr, y_tr)
        _audit_row_id_column(f"scaler:{rep_kind}", X_edges_tr[:, indices], row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_edges_tr[:, indices])
        X_te_s = scaler.transform(X_edges_te[:, indices])
        if trace is not None and rep_kind == "pearson_k100":
            trace["pearson_k100_indices"] = np.array(indices, copy=True)
            trace["pearson_k100_scaler_mean"] = np.array(scaler.mean_, copy=True)
        elif trace is not None and rep_kind == "strict_fd_020_pearson_k100":
            trace["strict_fd_020_pearson_k100_indices"] = np.array(indices, copy=True)
        if rep_kind == "pearson_k100_plus_motion":
            _audit_row_id_column(f"scaler:{rep_kind}_motion", motion_tr, row_ids_tr, row_audit_hook)
            m_sc = StandardScaler()
            X_tr_s = np.hstack([X_tr_s, m_sc.fit_transform(motion_tr)])
            X_te_s = np.hstack([X_te_s, m_sc.transform(motion_te)])
        return X_tr_s, X_te_s

    if rep_kind == "tangent_k100":
        if tangent_tr is None or tangent_te is None:
            raise ValueError("tangent_k100 requires precomputed tangent_tr and tangent_te")
        _audit_row_id_column(f"feature_selection:{rep_kind}", tangent_tr, row_ids_tr, row_audit_hook)
        indices = _select_k100_indices(tangent_tr, y_tr)
        _audit_row_id_column(f"scaler:{rep_kind}", tangent_tr[:, indices], row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(tangent_tr[:, indices])
        X_te_s = scaler.transform(tangent_te[:, indices])
        if trace is not None:
            trace["tangent_k100_indices"] = np.array(indices, copy=True)
        return X_tr_s, X_te_s

    if rep_kind in {"resid_k100", "strict_fd_020_resid_k100"}:
        X_tr_res, ols_coeffs = _fit_ols_motion_residualization(X_edges_tr, motion_tr)
        X_te_res = _apply_ols_motion_residualization(X_edges_te, motion_te, ols_coeffs)
        _audit_row_id_column(f"feature_selection:{rep_kind}", X_tr_res, row_ids_tr, row_audit_hook)
        indices = _select_k100_indices(X_tr_res, y_tr)
        _audit_row_id_column(f"scaler:{rep_kind}", X_tr_res[:, indices], row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_res[:, indices])
        X_te_s = scaler.transform(X_te_res[:, indices])
        if trace is not None and rep_kind == "resid_k100":
            trace["resid_ols_coeffs"] = np.array(ols_coeffs, copy=True)
            trace["resid_k100_indices"] = np.array(indices, copy=True)
        elif trace is not None and rep_kind == "strict_fd_020_resid_k100":
            trace["strict_fd_020_resid_ols_coeffs"] = np.array(ols_coeffs, copy=True)
        return X_tr_s, X_te_s

    if rep_kind in {"combat_k100", "combat_pca30", "combat_plus_motion"}:
        if combat_tr is None or combat_te is None:
            if inst_tr is None or inst_te is None or agesex_tr is None or agesex_te is None:
                raise ValueError(f"{rep_kind} requires inst and agesex arrays or pre-harmonized combat matrices")
            harm = InFoldCombatHarmonizer()
            combat_tr = harm.fit_transform(X_edges_tr, inst_tr, agesex_tr)
            combat_te = harm.transform(X_edges_te, inst_te, agesex_te)
            if trace is not None and harm.estimates_ is not None:
                trace["combat_gamma_star"] = np.array(harm.estimates_["gamma.star"], copy=True)
                trace["combat_delta_star"] = np.array(harm.estimates_["delta.star"], copy=True)
                trace["combat_stand_mean"] = np.array(harm.estimates_["stand.mean"][:, 0], copy=True)
                trace["combat_var_pooled"] = np.array(harm.estimates_["var.pooled"], copy=True)

        if rep_kind == "combat_pca30":
            n_comp = max(2, min(30, combat_tr.shape[0] - 1, combat_tr.shape[1]))
            _audit_row_id_column(f"scaler:{rep_kind}", combat_tr, row_ids_tr, row_audit_hook)
            sc = StandardScaler()
            X_tr_cs = sc.fit_transform(combat_tr)
            X_te_cs = sc.transform(combat_te)
            _audit_row_id_column(f"pca:{rep_kind}", X_tr_cs, row_ids_tr, row_audit_hook)
            pca = PCA(n_components=n_comp, random_state=seed)
            return pca.fit_transform(X_tr_cs), pca.transform(X_te_cs)

        _audit_row_id_column(f"feature_selection:{rep_kind}", combat_tr, row_ids_tr, row_audit_hook)
        indices = _select_k100_indices(combat_tr, y_tr)
        _audit_row_id_column(f"scaler:{rep_kind}", combat_tr[:, indices], row_ids_tr, row_audit_hook)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(combat_tr[:, indices])
        X_te_s = scaler.transform(combat_te[:, indices])
        if rep_kind == "combat_plus_motion":
            _audit_row_id_column(f"scaler:{rep_kind}_motion", motion_tr, row_ids_tr, row_audit_hook)
            m_sc = StandardScaler()
            X_tr_s = np.hstack([X_tr_s, m_sc.fit_transform(motion_tr)])
            X_te_s = np.hstack([X_te_s, m_sc.transform(motion_te)])
        return X_tr_s, X_te_s

    raise ValueError(f"Unknown representation kind: {rep_kind}")


def select_decision_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
) -> float:
    """
    Deterministically select decision threshold tau in [0.05, 0.95] maximizing balanced accuracy
    on out-of-fold predictions ONLY; ties break closest to 0.50, then smaller threshold.
    """
    best_tau = 0.50
    best_bacc = -1.0
    for tau in THRESHOLD_GRID:
        preds = (y_probs >= tau).astype(np.int64)
        bacc = float(balanced_accuracy_score(y_true, preds))
        if (bacc > best_bacc + 1e-12) or (
            abs(bacc - best_bacc) <= 1e-12
            and (
                abs(float(tau) - 0.50) < abs(best_tau - 0.50) - 1e-12
                or (
                    abs(abs(float(tau) - 0.50) - abs(best_tau - 0.50)) <= 1e-12
                    and float(tau) < best_tau
                )
            )
        ):
            best_bacc = bacc
            best_tau = float(tau)
    return best_tau


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute ROC-AUC, accuracy, majority-class accuracy, balanced accuracy, sensitivity, specificity."""
    y_t = y_true.astype(np.int64)
    y_p = y_pred.astype(np.int64)
    pos = y_t == 1
    neg = y_t == 0
    tp = int(np.sum(y_p[pos] == 1))
    tn = int(np.sum(y_p[neg] == 0))
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    sens = float(tp / n_pos) if n_pos > 0 else float("nan")
    spec = float(tn / n_neg) if n_neg > 0 else float("nan")
    bacc = 0.5 * (sens + spec) if (n_pos > 0 and n_neg > 0) else float("nan")
    acc = float(np.mean(y_p == y_t))
    maj_acc = float(max(n_pos, n_neg) / max(1, len(y_t)))
    auc = _fast_binary_roc_auc(y_t, y_prob)
    return {
        "roc_auc": auc,
        "accuracy": acc,
        "majority_class_acc": maj_acc,
        "balanced_accuracy": bacc,
        "sensitivity": sens,
        "specificity": spec,
    }


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Compute point estimates and 95% stratified bootstrap CIs for all binary classification metrics."""
    point = compute_binary_metrics(y_true, y_prob, y_pred)
    y_t = y_true.astype(np.int64)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0 or n_boot <= 0:
        return {
            **point,
            "roc_auc_ci": [point["roc_auc"], point["roc_auc"]],
            "accuracy_ci": [point["accuracy"], point["accuracy"]],
            "balanced_accuracy_ci": [point["balanced_accuracy"], point["balanced_accuracy"]],
            "sensitivity_ci": [point["sensitivity"], point["sensitivity"]],
            "specificity_ci": [point["specificity"], point["specificity"]],
            "acc_minus_majority": point["accuracy"] - point["majority_class_acc"],
            "acc_minus_majority_ci": [
                point["accuracy"] - point["majority_class_acc"],
                point["accuracy"] - point["majority_class_acc"],
            ],
        }

    rng = np.random.default_rng(seed)
    keys = ("roc_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity")
    buf = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([s_pos, s_neg])
        m = compute_binary_metrics(y_t[idx], y_prob[idx], y_pred[idx])
        for k in keys:
            buf[k][b] = m[k]

    out: Dict[str, Any] = dict(point)
    for k in keys:
        lo, hi = np.percentile(buf[k], [2.5, 97.5])
        out[f"{k}_ci"] = [float(lo), float(hi)]
    maj = point["majority_class_acc"]
    out["acc_minus_majority"] = float(point["accuracy"] - maj)
    out["acc_minus_majority_ci"] = [
        float(out["accuracy_ci"][0] - maj),
        float(out["accuracy_ci"][1] - maj),
    ]
    return out


def _paired_bootstrap_vs_cov(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_pred_a: np.ndarray,
    y_prob_cov: np.ndarray,
    y_pred_cov: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """Compute paired bootstrap differences (AUC, Accuracy, Balanced Accuracy) against covariate baseline."""
    m_a = compute_binary_metrics(y_true, y_prob_a, y_pred_a)
    m_b = compute_binary_metrics(y_true, y_prob_cov, y_pred_cov)
    d_auc = m_a["roc_auc"] - m_b["roc_auc"]
    d_acc = m_a["accuracy"] - m_b["accuracy"]
    d_bacc = m_a["balanced_accuracy"] - m_b["balanced_accuracy"]

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0 or n_boot <= 0:
        return {
            "delta_auc": d_auc,
            "delta_auc_ci": [d_auc, d_auc],
            "delta_accuracy": d_acc,
            "delta_accuracy_ci": [d_acc, d_acc],
            "delta_balanced_accuracy": d_bacc,
            "delta_balanced_accuracy_ci": [d_bacc, d_bacc],
        }

    rng = np.random.default_rng(seed)
    b_auc = np.empty(n_boot, dtype=np.float64)
    b_acc = np.empty(n_boot, dtype=np.float64)
    b_bacc = np.empty(n_boot, dtype=np.float64)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([s_pos, s_neg])
        ma = compute_binary_metrics(y_true[idx], y_prob_a[idx], y_pred_a[idx])
        mb = compute_binary_metrics(y_true[idx], y_prob_cov[idx], y_pred_cov[idx])
        b_auc[b] = ma["roc_auc"] - mb["roc_auc"]
        b_acc[b] = ma["accuracy"] - mb["accuracy"]
        b_bacc[b] = ma["balanced_accuracy"] - mb["balanced_accuracy"]

    return {
        "delta_auc": float(d_auc),
        "delta_auc_ci": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))],
        "delta_accuracy": float(d_acc),
        "delta_accuracy_ci": [float(np.percentile(b_acc, 2.5)), float(np.percentile(b_acc, 97.5))],
        "delta_balanced_accuracy": float(d_bacc),
        "delta_balanced_accuracy_ci": [
            float(np.percentile(b_bacc, 2.5)),
            float(np.percentile(b_bacc, 97.5)),
        ],
    }


def _institution_bootstrap_ci(
    y_true: np.ndarray,
    institutions: np.ndarray,
    unique_sites: Sequence[str],
    m_prob: np.ndarray,
    m_pred: np.ndarray,
    cov_prob: np.ndarray,
    cov_pred: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Institution-level cluster bootstrap (resampling the 5 institutions with replacement).
    More conservative than subject-level resampling; skips degenerate 1-class draws via nanpercentile.
    """
    point = compute_binary_metrics(y_true, m_prob, m_pred)
    cov_pt = compute_binary_metrics(y_true, cov_prob, cov_pred)
    d_auc = point["roc_auc"] - cov_pt["roc_auc"]
    d_acc = point["accuracy"] - cov_pt["accuracy"]
    d_bacc = point["balanced_accuracy"] - cov_pt["balanced_accuracy"]
    maj = point["majority_class_acc"]

    site_list = list(unique_sites)
    if len(site_list) < 2 or n_boot <= 0:
        return {
            "n_institutions": len(site_list),
            "roc_auc_ci": [point["roc_auc"], point["roc_auc"]],
            "accuracy_ci": [point["accuracy"], point["accuracy"]],
            "balanced_accuracy_ci": [point["balanced_accuracy"], point["balanced_accuracy"]],
            "sensitivity_ci": [point["sensitivity"], point["sensitivity"]],
            "specificity_ci": [point["specificity"], point["specificity"]],
            "acc_minus_majority_ci": [point["accuracy"] - maj, point["accuracy"] - maj],
            "delta_auc_ci": [d_auc, d_auc],
            "delta_accuracy_ci": [d_acc, d_acc],
            "delta_balanced_accuracy_ci": [d_bacc, d_bacc],
        }

    site_idx = [np.where(institutions == s)[0] for s in site_list]
    rng = np.random.default_rng(seed + 1000)
    keys = ("roc_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity")
    buf = {k: np.full(n_boot, np.nan, dtype=np.float64) for k in keys}
    d_buf = {k: np.full(n_boot, np.nan, dtype=np.float64) for k in ("delta_auc", "delta_accuracy", "delta_balanced_accuracy")}
    n_sites = len(site_idx)
    for b in range(n_boot):
        chosen = rng.integers(0, n_sites, size=n_sites)
        idx = np.concatenate([site_idx[int(c)] for c in chosen])
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        ma = compute_binary_metrics(y_b, m_prob[idx], m_pred[idx])
        mb = compute_binary_metrics(y_b, cov_prob[idx], cov_pred[idx])
        for k in keys:
            buf[k][b] = ma[k]
        d_buf["delta_auc"][b] = ma["roc_auc"] - mb["roc_auc"]
        d_buf["delta_accuracy"][b] = ma["accuracy"] - mb["accuracy"]
        d_buf["delta_balanced_accuracy"][b] = ma["balanced_accuracy"] - mb["balanced_accuracy"]

    def _nan_ci(arr: np.ndarray, fallback: float) -> List[float]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return [float(fallback), float(fallback)]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return [float(lo), float(hi)]

    acc_ci = _nan_ci(buf["accuracy"], point["accuracy"])
    return {
        "n_institutions": n_sites,
        "roc_auc_ci": _nan_ci(buf["roc_auc"], point["roc_auc"]),
        "accuracy_ci": acc_ci,
        "balanced_accuracy_ci": _nan_ci(buf["balanced_accuracy"], point["balanced_accuracy"]),
        "sensitivity_ci": _nan_ci(buf["sensitivity"], point["sensitivity"]),
        "specificity_ci": _nan_ci(buf["specificity"], point["specificity"]),
        "acc_minus_majority_ci": [float(acc_ci[0] - maj), float(acc_ci[1] - maj)],
        "delta_auc_ci": _nan_ci(d_buf["delta_auc"], d_auc),
        "delta_accuracy_ci": _nan_ci(d_buf["delta_accuracy"], d_acc),
        "delta_balanced_accuracy_ci": _nan_ci(d_buf["delta_balanced_accuracy"], d_bacc),
    }


def _within_institution_mean_auc_bootstrap(
    y_true: np.ndarray,
    institutions: np.ndarray,
    unique_sites: Sequence[str],
    m_prob: np.ndarray,
    cov_prob: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Paired bootstrap resampling subjects stratified WITHIN each institution:
    each resample recomputes per-site ROC-AUCs and averages across institutions.
    Immune to cross-site prevalence confounding.
    """
    site_list = list(unique_sites)
    y_t = y_true.astype(np.int64)
    site_model_aucs: Dict[str, float] = {}
    site_cov_aucs: Dict[str, float] = {}
    site_pos_neg: List[Tuple[np.ndarray, np.ndarray]] = []
    for s in site_list:
        m = institutions == s
        site_model_aucs[s] = _fast_binary_roc_auc(y_t[m], m_prob[m])
        site_cov_aucs[s] = _fast_binary_roc_auc(y_t[m], cov_prob[m])
        site_pos_neg.append((np.where(m & (y_t == 1))[0], np.where(m & (y_t == 0))[0]))

    mean_m = float(np.mean([site_model_aucs[s] for s in site_list]))
    mean_c = float(np.mean([site_cov_aucs[s] for s in site_list]))
    delta_mean = float(mean_m - mean_c)
    n_sites_beating_cov = int(sum(1 for s in site_list if site_model_aucs[s] > site_cov_aucs[s]))

    if n_boot <= 0 or any(len(p) == 0 or len(n) == 0 for p, n in site_pos_neg):
        return {
            "n_institutions": len(site_list),
            "mean_site_roc_auc": mean_m,
            "mean_site_roc_auc_ci": [mean_m, mean_m],
            "cov_mean_site_roc_auc": mean_c,
            "delta_mean_site_auc": delta_mean,
            "delta_mean_site_auc_ci": [delta_mean, delta_mean],
            "n_sites_beating_cov": n_sites_beating_cov,
            "n_sites_total": len(site_list),
        }

    rng = np.random.default_rng(seed + 2000)
    b_mean_m = np.empty(n_boot, dtype=np.float64)
    b_delta = np.empty(n_boot, dtype=np.float64)
    n_sites = len(site_list)
    for b in range(n_boot):
        s_m_vals = np.empty(n_sites, dtype=np.float64)
        s_c_vals = np.empty(n_sites, dtype=np.float64)
        for s_i, (p_idx, n_idx) in enumerate(site_pos_neg):
            sp = rng.choice(p_idx, size=len(p_idx), replace=True)
            sn = rng.choice(n_idx, size=len(n_idx), replace=True)
            idx_s = np.concatenate([sp, sn])
            s_m_vals[s_i] = _fast_binary_roc_auc(y_t[idx_s], m_prob[idx_s])
            s_c_vals[s_i] = _fast_binary_roc_auc(y_t[idx_s], cov_prob[idx_s])
        mm = float(np.mean(s_m_vals))
        mc = float(np.mean(s_c_vals))
        b_mean_m[b] = mm
        b_delta[b] = mm - mc

    return {
        "n_institutions": n_sites,
        "mean_site_roc_auc": mean_m,
        "mean_site_roc_auc_ci": [
            float(np.percentile(b_mean_m, 2.5)),
            float(np.percentile(b_mean_m, 97.5)),
        ],
        "cov_mean_site_roc_auc": mean_c,
        "delta_mean_site_auc": delta_mean,
        "delta_mean_site_auc_ci": [
            float(np.percentile(b_delta, 2.5)),
            float(np.percentile(b_delta, 97.5)),
        ],
        "n_sites_beating_cov": n_sites_beating_cov,
        "n_sites_total": n_sites,
    }


def evaluate_improvement_criterion(
    pooled: Dict[str, Any],
    vs_motion_age_sex: Dict[str, Any],
    within_site_bootstrap: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate pre-declared 3-part improvement rule:
      (a) Pooled outer AUC beats motion+age+sex with paired-bootstrap CI lower bound > 0;
      (b) Mean per-institution AUC beats motion+age+sex with within-institution paired-bootstrap
          CI lower bound > 0 AND beats the baseline in >= 4 of 5 institutions;
      (c) Accuracy > majority-class accuracy (CI lower bound > majority) AND balanced accuracy > 0.5
          (CI lower bound > 0.5).
    """
    pooled_delta_auc = float(vs_motion_age_sex["delta_auc"])
    pooled_delta_auc_ci_lo = float(vs_motion_age_sex["delta_auc_ci"][0])
    cond_a = (pooled_delta_auc > 0.0) and (pooled_delta_auc_ci_lo > 0.0)

    mean_site_delta = float(within_site_bootstrap["delta_mean_site_auc"])
    mean_site_delta_ci_lo = float(within_site_bootstrap["delta_mean_site_auc_ci"][0])
    n_sites_beating = int(within_site_bootstrap["n_sites_beating_cov"])
    n_sites_total = int(within_site_bootstrap["n_sites_total"])
    min_sites_required = 4 if n_sites_total == 5 else max(1, math.ceil(0.8 * n_sites_total))
    cond_b_ci = (mean_site_delta > 0.0) and (mean_site_delta_ci_lo > 0.0)
    cond_b_sites = n_sites_beating >= min_sites_required
    cond_b = cond_b_ci and cond_b_sites

    maj_acc = float(pooled["majority_class_acc"])
    acc = float(pooled["accuracy"])
    acc_ci_lo = float(pooled["accuracy_ci"][0])
    bacc = float(pooled["balanced_accuracy"])
    bacc_ci_lo = float(pooled["balanced_accuracy_ci"][0])
    cond_c_acc = (acc > maj_acc) and (acc_ci_lo > maj_acc)
    cond_c_bacc = (bacc > 0.5) and (bacc_ci_lo > 0.5)
    cond_c = cond_c_acc and cond_c_bacc

    is_improvement = bool(cond_a and cond_b and cond_c)
    outcome_wording = (
        "improvement — hypothesis for a new cohort (NYU is not sealed)"
        if is_improvement
        else "no improvement over covariates in this design"
    )
    return {
        "criterion_a_pooled_auc_beats_cov_ci_gt_0": cond_a,
        "criterion_b_mean_site_auc_beats_cov_ci_gt_0": cond_b_ci,
        "criterion_b_beats_cov_in_ge_4_of_5_sites": cond_b_sites,
        "criterion_b_per_site_passed": cond_b,
        "criterion_c_acc_beats_majority_ci": cond_c_acc,
        "criterion_c_bacc_beats_half_ci": cond_c_bacc,
        "criterion_c_passed": cond_c,
        "n_sites_beating_cov": n_sites_beating,
        "min_sites_required": min_sites_required,
        "is_improvement": is_improvement,
        "outcome_wording": outcome_wording,
    }


def _compute_fold_tangent_whitenings(
    covs: np.ndarray,
    institutions: np.ndarray,
    subsets: Sequence[frozenset],
) -> Dict[frozenset, np.ndarray]:
    """
    Fit Riemannian Fréchet reference mean and inverse-sqrt whitening matrix strictly
    on each training-institution subset (zero held-out rows participate).
    """
    whitenings: Dict[frozenset, np.ndarray] = {}
    for tr_sites in subsets:
        if not tr_sites:
            continue
        mask = np.isin(institutions, list(tr_sites))
        gmean = _fast_geometric_mean(covs[mask], max_iter=30, tol=1e-7)
        whitenings[tr_sites] = _map_eigenvalues(lambda x: 1.0 / np.sqrt(x), gmean)
    return whitenings


def _fit_predict_split_candidates(
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    y_all: np.ndarray,
    pearson_edges_all: np.ndarray,
    graph_deg_all: np.ndarray,
    motion_all: np.ndarray,
    agesex_all: np.ndarray,
    covs_all: Optional[np.ndarray],
    tangent_whitening: Optional[np.ndarray],
    failing_config_ids: Set[str],
    inst_all: Optional[np.ndarray] = None,
    seed: int = DEFAULT_RANDOM_STATE,
    trace: Optional[Dict[str, Any]] = None,
    fold_label: str = "split",
    conv_warnings_log: Optional[Dict[str, Dict[str, int]]] = None,
    row_audit_hook: Optional[Callable[[str, np.ndarray], None]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, str]]:
    """
    Fit all 3 baselines and all 32 base configs strictly on `tr_idx` and predict on `te_idx`.
    Projects `covs_all[tr_idx]` and `covs_all[te_idx]` separately through the training-fitted
    Fréchet whitening matrix, and shares in-fold ComBat harmonization across ComBat configs.
    """
    y_tr = y_all[tr_idx]
    min_cnt_tr = int(np.min(np.bincount(y_tr.astype(np.int64), minlength=2)))

    baseline_probs: Dict[str, np.ndarray] = {}
    for bname in ("motion", "age_sex", "motion_age_sex"):
        baseline_probs[bname] = fit_predict_baseline(
            kind=bname,
            motion_tr=motion_all[tr_idx],
            motion_te=motion_all[te_idx],
            agesex_tr=agesex_all[tr_idx],
            agesex_te=agesex_all[te_idx],
            y_tr=y_tr,
            seed=seed,
        )

    # Precompute strict low-FD training subset (mean FD <= 0.20 mm) if sufficient samples exist
    strict_mask_rel = motion_all[tr_idx, 0] <= STRICT_FD_CUTOFF_MM
    if int(np.sum(strict_mask_rel)) >= 20 and int(np.min(np.bincount(y_tr[strict_mask_rel], minlength=2))) >= 5:
        strict_tr_idx = tr_idx[strict_mask_rel]
    else:
        strict_tr_idx = tr_idx

    rep_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    combat_pair_cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
    cfg_probs: Dict[str, np.ndarray] = {}
    cfg_errors: Dict[str, str] = {}

    for cfg_id, rep_kind, learner_name, balancing_mode in BASE_CONFIGS:
        if cfg_id in failing_config_ids:
            cfg_errors[cfg_id] = f"Injected synthetic failure for {cfg_id}"
            continue
        try:
            if rep_kind not in rep_cache:
                eff_tr_idx = strict_tr_idx if rep_kind.startswith("strict_fd_020_") else tr_idx
                y_tr_eff = y_all[eff_tr_idx]
                t_tr: Optional[np.ndarray] = None
                t_te: Optional[np.ndarray] = None
                if rep_kind == "tangent_k100" and covs_all is not None and tangent_whitening is not None:
                    t_tr = _project_covariances_to_tangent(covs_all[eff_tr_idx], tangent_whitening)
                    t_te = _project_covariances_to_tangent(covs_all[te_idx], tangent_whitening)
                    if trace is not None:
                        trace["tangent_whitening"] = np.array(tangent_whitening, copy=True)
                        trace["tangent_tr_proj"] = np.array(t_tr, copy=True)

                c_tr: Optional[np.ndarray] = None
                c_te: Optional[np.ndarray] = None
                if rep_kind.startswith("combat_"):
                    if combat_pair_cache is None:
                        if inst_all is None:
                            raise ValueError("ComBat representations require inst_all")
                        harm = InFoldCombatHarmonizer()
                        c_tr = harm.fit_transform(
                            pearson_edges_all[tr_idx], inst_all[tr_idx], agesex_all[tr_idx]
                        )
                        c_te = harm.transform(
                            pearson_edges_all[te_idx], inst_all[te_idx], agesex_all[te_idx]
                        )
                        combat_pair_cache = (c_tr, c_te)
                        if trace is not None and harm.estimates_ is not None:
                            trace["combat_gamma_star"] = np.array(harm.estimates_["gamma.star"], copy=True)
                            trace["combat_delta_star"] = np.array(harm.estimates_["delta.star"], copy=True)
                            trace["combat_stand_mean"] = np.array(harm.estimates_["stand.mean"][:, 0], copy=True)
                            trace["combat_var_pooled"] = np.array(harm.estimates_["var.pooled"], copy=True)
                    else:
                        c_tr, c_te = combat_pair_cache

                X_tr_rep, X_te_rep = extract_representation_for_split(
                    rep_kind=rep_kind,
                    X_edges_tr=pearson_edges_all[eff_tr_idx],
                    X_edges_te=pearson_edges_all[te_idx],
                    y_tr=y_tr_eff,
                    motion_tr=motion_all[eff_tr_idx],
                    motion_te=motion_all[te_idx],
                    graph_deg_tr=graph_deg_all[eff_tr_idx],
                    graph_deg_te=graph_deg_all[te_idx],
                    tangent_tr=t_tr,
                    tangent_te=t_te,
                    combat_tr=c_tr,
                    combat_te=c_te,
                    seed=seed,
                    trace=trace,
                    row_ids_tr=eff_tr_idx,
                    row_audit_hook=row_audit_hook,
                )
                rep_cache[rep_kind] = (X_tr_rep, y_tr_eff, X_te_rep, eff_tr_idx)
            X_tr_rep, y_tr_eff, X_te_rep, eff_tr_idx = rep_cache[rep_kind]
            cfg_trace = trace.setdefault("configs", {}).setdefault(cfg_id, {}) if trace is not None else None
            X_tr_bal, y_tr_bal = apply_training_balancing(
                X_tr_rep,
                y_tr_eff,
                balancing_mode=balancing_mode,
                seed=seed,
                trace=cfg_trace,
                row_ids_tr=eff_tr_idx,
                row_audit_hook=row_audit_hook,
            )
            _audit_row_id_column(
                f"scaler:learner_pipeline:{cfg_id}",
                X_tr_rep,
                eff_tr_idx,
                row_audit_hook,
            )
            min_cnt_eff = int(np.min(np.bincount(y_tr_eff.astype(np.int64), minlength=2)))
            min_cnt_bal = int(np.min(np.bincount(y_tr_bal.astype(np.int64), minlength=2)))
            clf = build_hybrid_learner(
                learner_name=learner_name,
                use_class_weight=(balancing_mode == "class_weight"),
                y_train_min_class_count=min(min_cnt_eff, min_cnt_bal),
                seed=seed,
            )
            with warnings.catch_warnings(record=True) as fit_w:
                warnings.simplefilter("always", ConvergenceWarning)
                clf.fit(X_tr_bal, y_tr_bal)
            conv_cnt = sum(1 for w in fit_w if issubclass(w.category, ConvergenceWarning))
            if conv_cnt > 0:
                if conv_warnings_log is not None:
                    conv_warnings_log.setdefault(cfg_id, {})[fold_label] = (
                        conv_warnings_log.get(cfg_id, {}).get(fold_label, 0) + conv_cnt
                    )
                raise RuntimeError(
                    f"Non-converged fit ({conv_cnt} ConvergenceWarning) on {fold_label}"
                )
            probs = clf.predict_proba(X_te_rep)[:, 1]
            if not np.all(np.isfinite(probs)):
                raise ValueError(f"Non-finite predicted probabilities for {cfg_id}")
            cfg_probs[cfg_id] = probs
        except Exception as exc:
            cfg_errors[cfg_id] = str(exc)

    return baseline_probs, cfg_probs, cfg_errors


def _evaluate_ensemble_outer_fold(
    ens_id: str,
    ens_kind: str,
    tr_idx: np.ndarray,
    inner_oof_base: Dict[str, np.ndarray],
    inner_oof_base_auc: Dict[str, float],
    inner_oof_bas: Dict[str, np.ndarray],
    outer_base: Dict[str, np.ndarray],
    outer_bas: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    inst_tr: np.ndarray,
    seed: int = DEFAULT_RANDOM_STATE,
    trace: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate one hybrid ensemble inside a single outer fold:
    - Computes inner OOF probabilities (cross-fitted across the 4 inner sites for stacking/late-fusion)
    - Selects ensemble decision threshold tau strictly on those inner OOF probabilities
    - Refits meta-learner (if stacking/late-fusion) on all inner OOF probabilities of `tr_idx`
    - Predicts on outer test set without ever inspecting outer labels/features during selection or fitting
    Returns: (inner_oof_probs_tr, outer_probs_te, inner_threshold)
    """
    valid_base_ids = [cid for cid, _, _, _ in BASE_CONFIGS if cid in inner_oof_base and cid in outer_base]
    if not valid_base_ids:
        raise RuntimeError(f"No valid base configurations available for {ens_id}")

    ranked_base = sorted(
        valid_base_ids,
        key=lambda cid: (-inner_oof_base_auc.get(cid, -1.0), cid),
    )

    if ens_kind == "soft_vote_diverse":
        members = [cid for cid in DIVERSE_CONN_IDS if cid in valid_base_ids] or ranked_base[:3]
        inner_probs = np.mean([inner_oof_base[c] for c in members], axis=0)
        outer_probs = np.mean([outer_base[c] for c in members], axis=0)
        tau = select_decision_threshold(y_tr, inner_probs)
        return inner_probs, outer_probs, tau

    if ens_kind == "soft_vote_top3_inner":
        members = ranked_base[: min(3, len(ranked_base))]
        inner_probs = np.mean([inner_oof_base[c] for c in members], axis=0)
        outer_probs = np.mean([outer_base[c] for c in members], axis=0)
        tau = select_decision_threshold(y_tr, inner_probs)
        return inner_probs, outer_probs, tau

    # Stacking / late fusion: assemble meta-feature columns from inner OOF and outer test probabilities
    if ens_kind == "stacking_conn_only":
        members = [cid for cid in STACK_CONN_IDS if cid in valid_base_ids] or ranked_base[:4]
        X_meta_inner = np.column_stack([inner_oof_base[c] for c in members])
        X_meta_outer = np.column_stack([outer_base[c] for c in members])
    elif ens_kind == "late_fusion_best_conn_cov":
        best_conn = ranked_base[0]
        X_meta_inner = np.column_stack([inner_oof_bas["motion_age_sex"], inner_oof_base[best_conn]])
        X_meta_outer = np.column_stack([outer_bas["motion_age_sex"], outer_base[best_conn]])
    elif ens_kind == "stacking_with_combined_cov":
        members = [cid for cid in DIVERSE_CONN_IDS if cid in valid_base_ids] or ranked_base[:3]
        X_meta_inner = np.column_stack(
            [inner_oof_bas["motion_age_sex"]] + [inner_oof_base[c] for c in members]
        )
        X_meta_outer = np.column_stack(
            [outer_bas["motion_age_sex"]] + [outer_base[c] for c in members]
        )
    elif ens_kind == "stacking_with_separate_cov_top3":
        members = ranked_base[: min(3, len(ranked_base))]
        X_meta_inner = np.column_stack(
            [inner_oof_bas["motion"], inner_oof_bas["age_sex"]] + [inner_oof_base[c] for c in members]
        )
        X_meta_outer = np.column_stack(
            [outer_bas["motion"], outer_bas["age_sex"]] + [outer_base[c] for c in members]
        )
    else:
        raise ValueError(f"Unknown ensemble kind: {ens_kind}")

    meta_template = LogisticRegression(
        C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed
    )

    # Inner cross-fit of the meta-learner across inner institutions so threshold tau is never in-sample
    inner_meta_oof = np.zeros(len(y_tr), dtype=np.float64)
    inner_sites = sorted(set(str(s) for s in inst_tr))
    if len(inner_sites) >= 2:
        for s_in in inner_sites:
            val_m = inst_tr == s_in
            tr_m = ~val_m
            m_clf = clone(meta_template)
            m_clf.fit(X_meta_inner[tr_m], y_tr[tr_m])
            inner_meta_oof[val_m] = m_clf.predict_proba(X_meta_inner[val_m])[:, 1]
    else:
        meta_template.fit(X_meta_inner, y_tr)
        inner_meta_oof = meta_template.predict_proba(X_meta_inner)[:, 1]

    tau = select_decision_threshold(y_tr, inner_meta_oof)

    # Fit final outer meta-learner strictly on inner OOF matrix of S_train (never touching S_outer)
    final_meta = clone(meta_template)
    final_meta.fit(X_meta_inner, y_tr)
    outer_probs = final_meta.predict_proba(X_meta_outer)[:, 1]
    if trace is not None:
        trace.setdefault("stacking", {})[ens_id] = {
            "coef": np.array(final_meta.coef_, copy=True),
            "intercept": np.array(final_meta.intercept_, copy=True),
            "threshold": tau,
        }
    return inner_meta_oof, outer_probs, tau


def run_nested_cohort_evaluation(
    cohort: CohortData,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_RANDOM_STATE,
    failing_config_ids: Optional[Set[str]] = None,
    subject_covs: Optional[np.ndarray] = None,
    progress_fn: Optional[Callable[[str], None]] = print,
    trace_out: Optional[Dict[str, Any]] = None,
    row_audit_hook: Optional[Callable[[str, np.ndarray], None]] = None,
) -> Dict[str, Any]:
    """
    Execute strict 5-outer x 4-inner nested LOIO evaluation across all 24 base configs,
    6 hybrid ensembles, and 3 non-imaging baselines on one cohort.
    """
    t0 = time.perf_counter()
    fail_set = set(failing_config_ids or ())
    y = cohort.labels.astype(np.int64)
    inst = np.asarray([str(s) for s in cohort.institutions])
    unique_sites = sorted(set(inst.tolist()))
    if len(unique_sites) < 3:
        raise ValueError(f"Nested LOIO requires >= 3 institutions; got {len(unique_sites)}")

    n_subj = len(y)
    graph_deg_all = compute_graph_node_degrees(cohort.pearson_z_edges)

    # Precompute per-subject Ledoit-Wolf covariances (each matrix uses ONLY that subject's
    # timeseries) and per-fold Fréchet reference whitening matrices strictly on training sites.
    t_tan0 = time.perf_counter()
    covs: Optional[np.ndarray] = None
    tangent_whitenings: Dict[frozenset, np.ndarray] = {}
    if cohort.timeseries_list:
        needed_subsets: List[frozenset] = []
        site_set = frozenset(unique_sites)
        for outer_s in unique_sites:
            tr_sites = site_set - {outer_s}
            needed_subsets.append(tr_sites)
            for inner_s in sorted(tr_sites):
                needed_subsets.append(tr_sites - {inner_s})
        unique_subsets = list(dict.fromkeys(needed_subsets))
        covs = subject_covs if subject_covs is not None else precompute_subject_covariances(cohort.timeseries_list)
        tangent_whitenings = _compute_fold_tangent_whitenings(
            covs=covs,
            institutions=inst,
            subsets=unique_subsets,
        )
    tangent_sec = round(time.perf_counter() - t_tan0, 3)

    all_base_ids = [cid for cid, _, _, _ in BASE_CONFIGS]
    all_ens_ids = [eid for eid, _, _ in ENSEMBLE_CONFIGS]
    all_cand_ids = all_base_ids + all_ens_ids
    conn_only_ids = all_base_ids + [eid for eid, _, uses_cov in ENSEMBLE_CONFIGS if not uses_cov]

    outer_probs: Dict[str, np.ndarray] = {k: np.full(n_subj, np.nan, dtype=np.float64) for k in all_cand_ids + ["motion", "age_sex", "motion_age_sex"]}
    outer_preds: Dict[str, np.ndarray] = {k: np.full(n_subj, -1, dtype=np.int64) for k in all_cand_ids + ["motion", "age_sex", "motion_age_sex"]}
    failed_candidates: Dict[str, str] = {}
    conv_warnings_log: Dict[str, Dict[str, int]] = {}

    nested_overall_prob = np.full(n_subj, np.nan, dtype=np.float64)
    nested_overall_pred = np.full(n_subj, -1, dtype=np.int64)
    nested_conn_prob = np.full(n_subj, np.nan, dtype=np.float64)
    nested_conn_pred = np.full(n_subj, -1, dtype=np.int64)

    outer_fold_selections: List[Dict[str, Any]] = []

    for f_idx, outer_site in enumerate(unique_sites, 1):
        if progress_fn is not None:
            progress_fn(f"[nested {cohort.name}] outer fold {f_idx}/{len(unique_sites)}")
        fold_trace = trace_out.setdefault(outer_site, {}) if trace_out is not None else None

        outer_mask = inst == outer_site
        outer_idx = np.where(outer_mask)[0]
        train_idx = np.where(~outer_mask)[0]
        y_tr_outer = y[train_idx]
        inst_tr_outer = inst[train_idx]
        tr_sites = sorted(set(inst_tr_outer.tolist()))

        # 1. Inner 4-fold LOIO across training institutions -> inner OOF probabilities
        inner_oof_base: Dict[str, np.ndarray] = {cid: np.full(len(train_idx), np.nan) for cid in all_base_ids}
        inner_oof_bas: Dict[str, np.ndarray] = {b: np.full(len(train_idx), np.nan) for b in ("motion", "age_sex", "motion_age_sex")}
        inner_bad_base: Set[str] = set(fail_set)

        for inner_site in tr_sites:
            in_val_mask = inst_tr_outer == inner_site
            in_val_idx = train_idx[in_val_mask]
            in_tr_idx = train_idx[~in_val_mask]
            in_key = frozenset(tr_sites) - {inner_site}
            b_in, c_in, err_in = _fit_predict_split_candidates(
                tr_idx=in_tr_idx,
                te_idx=in_val_idx,
                y_all=y,
                pearson_edges_all=cohort.pearson_z_edges,
                graph_deg_all=graph_deg_all,
                motion_all=cohort.motion_covariates,
                agesex_all=cohort.age_sex_covariates,
                covs_all=covs,
                tangent_whitening=tangent_whitenings.get(in_key),
                failing_config_ids=inner_bad_base,
                inst_all=inst,
                seed=seed,
                trace=fold_trace.setdefault("inner_splits", {}).setdefault(inner_site, {}) if fold_trace is not None else None,
                fold_label=f"inner:{outer_site}/{inner_site}",
                conv_warnings_log=conv_warnings_log,
                row_audit_hook=row_audit_hook,
            )
            for b, bp in b_in.items():
                inner_oof_bas[b][in_val_mask] = bp
            for cid, err_msg in err_in.items():
                inner_bad_base.add(cid)
                failed_candidates[cid] = err_msg
            for cid, cp in c_in.items():
                inner_oof_base[cid][in_val_mask] = cp

        valid_base_ids = [
            cid for cid in all_base_ids
            if cid not in inner_bad_base and np.all(np.isfinite(inner_oof_base[cid]))
        ]
        if not valid_base_ids:
            raise RuntimeError(f"All base configurations failed in outer fold {outer_site}")

        # 2. Outer fit on full train_idx -> outer test probabilities for baselines and valid base configs
        out_key = frozenset(tr_sites)
        b_out, c_out, err_out = _fit_predict_split_candidates(
            tr_idx=train_idx,
            te_idx=outer_idx,
            y_all=y,
            pearson_edges_all=cohort.pearson_z_edges,
            graph_deg_all=graph_deg_all,
            motion_all=cohort.motion_covariates,
            agesex_all=cohort.age_sex_covariates,
            covs_all=covs,
            tangent_whitening=tangent_whitenings.get(out_key),
            failing_config_ids=set(all_base_ids) - set(valid_base_ids),
            inst_all=inst,
            seed=seed,
            trace=fold_trace.setdefault("outer_fit", {}) if fold_trace is not None else None,
            fold_label=f"outer:{outer_site}",
            conv_warnings_log=conv_warnings_log,
            row_audit_hook=row_audit_hook,
        )
        for cid, err_msg in err_out.items():
            failed_candidates[cid] = err_msg
            if cid in valid_base_ids:
                valid_base_ids.remove(cid)

        # Thresholds & inner OOF AUCs for baselines + base configs
        inner_auc_map: Dict[str, float] = {}
        inner_bacc_map: Dict[str, float] = {}
        outer_tau_map: Dict[str, float] = {}

        for bname in ("motion", "age_sex", "motion_age_sex"):
            tau_b = select_decision_threshold(y_tr_outer, inner_oof_bas[bname])
            outer_probs[bname][outer_idx] = b_out[bname]
            outer_preds[bname][outer_idx] = (b_out[bname] >= tau_b).astype(np.int64)
            outer_tau_map[bname] = tau_b

        valid_inner_oof = {cid: inner_oof_base[cid] for cid in valid_base_ids}
        valid_outer_base = {cid: c_out[cid] for cid in valid_base_ids}
        for cid in valid_base_ids:
            p_in = valid_inner_oof[cid]
            tau_c = select_decision_threshold(y_tr_outer, p_in)
            auc_c = _fast_binary_roc_auc(y_tr_outer, p_in)
            bacc_c = float(balanced_accuracy_score(y_tr_outer, (p_in >= tau_c).astype(np.int64)))
            inner_auc_map[cid] = auc_c
            inner_bacc_map[cid] = bacc_c
            outer_tau_map[cid] = tau_c
            outer_probs[cid][outer_idx] = valid_outer_base[cid]
            outer_preds[cid][outer_idx] = (valid_outer_base[cid] >= tau_c).astype(np.int64)

        # 3. Hybrid ensembles (all inner OOF fitted/cross-fitted + threshold chosen inside train_idx)
        for ens_id, ens_kind, _ in ENSEMBLE_CONFIGS:
            if ens_id in fail_set:
                failed_candidates[ens_id] = f"Injected synthetic failure for {ens_id}"
                continue
            try:
                p_e_in, p_e_out, tau_e = _evaluate_ensemble_outer_fold(
                    ens_id=ens_id,
                    ens_kind=ens_kind,
                    tr_idx=train_idx,
                    inner_oof_base=valid_inner_oof,
                    inner_oof_base_auc=inner_auc_map,
                    inner_oof_bas=inner_oof_bas,
                    outer_base=valid_outer_base,
                    outer_bas=b_out,
                    y_tr=y_tr_outer,
                    inst_tr=inst_tr_outer,
                    seed=seed,
                    trace=fold_trace,
                )
                auc_e = _fast_binary_roc_auc(y_tr_outer, p_e_in)
                bacc_e = float(balanced_accuracy_score(y_tr_outer, (p_e_in >= tau_e).astype(np.int64)))
                inner_auc_map[ens_id] = auc_e
                inner_bacc_map[ens_id] = bacc_e
                outer_tau_map[ens_id] = tau_e
                outer_probs[ens_id][outer_idx] = p_e_out
                outer_preds[ens_id][outer_idx] = (p_e_out >= tau_e).astype(np.int64)
            except Exception as exc:
                failed_candidates[ens_id] = str(exc)

        # 4. Select NESTED_OVERALL and NESTED_CONN_ONLY winners strictly via inner OOF metrics
        valid_overall = [cid for cid in all_cand_ids if cid in inner_auc_map]
        best_overall_id = max(
            valid_overall,
            key=lambda cid: (inner_auc_map[cid], inner_bacc_map[cid], -all_cand_ids.index(cid)),
        )
        nested_overall_prob[outer_idx] = outer_probs[best_overall_id][outer_idx]
        nested_overall_pred[outer_idx] = outer_preds[best_overall_id][outer_idx]

        valid_conn = [cid for cid in conn_only_ids if cid in inner_auc_map]
        best_conn_id = max(
            valid_conn,
            key=lambda cid: (inner_auc_map[cid], inner_bacc_map[cid], -all_cand_ids.index(cid)),
        )
        nested_conn_prob[outer_idx] = outer_probs[best_conn_id][outer_idx]
        nested_conn_pred[outer_idx] = outer_preds[best_conn_id][outer_idx]

        outer_fold_selections.append(
            {
                "outer_site": outer_site,
                "n_outer": int(len(outer_idx)),
                "selected_overall_id": best_overall_id,
                "selected_overall_threshold": outer_tau_map[best_overall_id],
                "selected_overall_inner_auc": inner_auc_map[best_overall_id],
                "selected_conn_id": best_conn_id,
                "selected_conn_threshold": outer_tau_map[best_conn_id],
                "selected_conn_inner_auc": inner_auc_map[best_conn_id],
            }
        )
        if fold_trace is not None:
            fold_trace["selected_overall_id"] = best_overall_id
            fold_trace["selected_overall_threshold"] = outer_tau_map[best_overall_id]

    nested_loio_sec = round(time.perf_counter() - t0 - tangent_sec, 3)

    # Free tangent cache after outer folds complete
    del tangent_whitenings, covs
    gc.collect()

    # 5. Compute pooled and per-institution bootstrap metrics + paired diffs vs motion_age_sex
    t_boot0 = time.perf_counter()
    cov_prob = outer_probs["motion_age_sex"]
    cov_pred = outer_preds["motion_age_sex"]

    def _summarize_model(m_prob: np.ndarray, m_pred: np.ndarray) -> Dict[str, Any]:
        pooled = _bootstrap_metric_ci(y, m_prob, m_pred, n_boot=n_boot, seed=seed)
        paired_cov = _paired_bootstrap_vs_cov(
            y, m_prob, m_pred, cov_prob, cov_pred, n_boot=n_boot, seed=seed
        )
        within_site_boot = _within_institution_mean_auc_bootstrap(
            y, inst, unique_sites, m_prob, cov_prob, n_boot=n_boot, seed=seed
        )
        inst_boot = _institution_bootstrap_ci(
            y, inst, unique_sites, m_prob, m_pred, cov_prob, cov_pred, n_boot=n_boot, seed=seed
        )
        per_site: Dict[str, Any] = {}
        for site in unique_sites:
            m = inst == site
            site_m = _bootstrap_metric_ci(y[m], m_prob[m], m_pred[m], n_boot=n_boot, seed=seed)
            site_p = _paired_bootstrap_vs_cov(
                y[m], m_prob[m], m_pred[m], cov_prob[m], cov_pred[m], n_boot=n_boot, seed=seed
            )
            per_site[site] = {"n_subjects": int(np.sum(m)), **site_m, "vs_motion_age_sex": site_p}
        return {
            "pooled": pooled,
            "vs_motion_age_sex": paired_cov,
            "within_site_bootstrap": within_site_boot,
            "institution_bootstrap": inst_boot,
            "per_institution": per_site,
        }

    baselines_summary = {
        bname: {
            "recomputed_in_fold": True,
            **_summarize_model(outer_probs[bname], outer_preds[bname]),
        }
        for bname in ("motion", "age_sex", "motion_age_sex")
    }
    nested_overall_summary = _summarize_model(nested_overall_prob, nested_overall_pred)
    nested_conn_summary = _summarize_model(nested_conn_prob, nested_conn_pred)

    candidate_summaries: Dict[str, Any] = {}
    for cid in all_cand_ids:
        if cid in failed_candidates and not np.all(np.isfinite(outer_probs[cid])):
            candidate_summaries[cid] = {"status": "failed", "error": failed_candidates[cid]}
        else:
            meta_info: Dict[str, Any] = {"status": "ok"}
            for bid, rep, lrn, bal in BASE_CONFIGS:
                if bid == cid:
                    meta_info.update({"representation": rep, "learner": lrn, "balancing": bal})
            for eid, ekind, uses_cov in ENSEMBLE_CONFIGS:
                if eid == cid:
                    meta_info.update({"ensemble_kind": ekind, "uses_covariates": uses_cov})
            candidate_summaries[cid] = {**meta_info, **_summarize_model(outer_probs[cid], outer_preds[cid])}

    # Pre-declared "improvement" criterion (a) & (b) & (c) on nested_overall
    maj_acc = float(nested_overall_summary["pooled"]["majority_class_acc"])
    improvement_check = evaluate_improvement_criterion(
        pooled=nested_overall_summary["pooled"],
        vs_motion_age_sex=nested_overall_summary["vs_motion_age_sex"],
        within_site_bootstrap=nested_overall_summary["within_site_bootstrap"],
    )

    conv_by_cfg = {cid: int(sum(fmap.values())) for cid, fmap in sorted(conv_warnings_log.items())}
    return {
        "cohort_name": cohort.name,
        "n_subjects": int(n_subj),
        "n_tdc": int(np.sum(y == 0)),
        "n_adhd": int(np.sum(y == 1)),
        "majority_class_acc": maj_acc,
        "historical_reference": dict(HISTORICAL_STUDY2B_REFERENCE),
        "baselines": baselines_summary,
        "nested_overall": {
            **nested_overall_summary,
            "outer_fold_selections": outer_fold_selections,
            "improvement_check": improvement_check,
        },
        "nested_conn_only": nested_conn_summary,
        "candidates": candidate_summaries,
        "failed_configs": sorted(failed_candidates.keys()),
        "convergence_warnings_by_config": conv_by_cfg,
        "convergence_warnings_by_fold": {cid: dict(fmap) for cid, fmap in sorted(conv_warnings_log.items())},
        "timings_sec": {
            "tangent_precompute_sec": tangent_sec,
            "nested_loio_sec": nested_loio_sec,
            "bootstrap_sec": round(time.perf_counter() - t_boot0, 3),
            "total_cohort_sec": round(time.perf_counter() - t0, 3),
        },
    }


def run_full_hybrid_analysis(
    cohorts: Dict[str, CohortData],
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_RANDOM_STATE,
    checkpoint_path: Optional[Path] = None,
    failing_config_ids: Optional[Set[str]] = None,
    progress_fn: Optional[Callable[[str], None]] = print,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """
    Execute the complete pre-declared hybrid evaluation:
      1. Primary cohort (N=564)
      2. Sensitivity cohort (N=620)
    Null-only checkpoint tracks cohort completion / null metadata without partial metric leakage.
    """
    t0 = time.perf_counter()
    superset_key = "all_620" if "all_620" in cohorts and cohorts["all_620"].timeseries_list else "primary_564"
    covs_by_sid: Dict[str, np.ndarray] = {}
    cov_sec = 0.0
    if cohorts[superset_key].timeseries_list:
        tc0 = time.perf_counter()
        sup_covs = precompute_subject_covariances(cohorts[superset_key].timeseries_list)
        for idx_s, sid in enumerate(cohorts[superset_key].subject_ids):
            covs_by_sid[str(sid)] = sup_covs[idx_s]
        cov_sec = round(time.perf_counter() - tc0, 3)

    def _cohort_covs(c: CohortData) -> Optional[np.ndarray]:
        if not c.timeseries_list or not covs_by_sid:
            return None
        if all(str(sid) in covs_by_sid for sid in c.subject_ids):
            return np.asarray([covs_by_sid[str(sid)] for sid in c.subject_ids], dtype=np.float64)
        return None

    completed_keys: List[str] = []
    primary_res = run_nested_cohort_evaluation(
        cohort=cohorts["primary_564"],
        n_boot=n_boot,
        seed=seed,
        failing_config_ids=failing_config_ids,
        subject_covs=_cohort_covs(cohorts["primary_564"]),
        progress_fn=progress_fn,
    )
    completed_keys.append("primary_564")
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(
            json.dumps({"completed_cohorts": completed_keys, "null_only": True}) + "\n",
            encoding="utf-8",
        )

    sensitivity_res: Dict[str, Any] = {}
    if "all_620" in cohorts:
        sensitivity_res["all_620"] = run_nested_cohort_evaluation(
            cohort=cohorts["all_620"],
            n_boot=n_boot,
            seed=seed,
            failing_config_ids=failing_config_ids,
            subject_covs=_cohort_covs(cohorts["all_620"]),
            progress_fn=progress_fn,
        )
        completed_keys.append("all_620")
        if checkpoint_path is not None:
            checkpoint_path.write_text(
                json.dumps({"completed_cohorts": completed_keys, "null_only": True}) + "\n",
                encoding="utf-8",
            )

    return {
        "protocol_version": "exploratory_hybrid_nested_loio_32_plus_6",
        "exploratory_notice": "NYU was scored once in Study 2 and is no longer sealed. Any positive signal is a hypothesis for a new cohort, not confirmatory.",
        "n_workers": int(n_workers),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "primary_564": primary_res,
        "sensitivity_analyses": sensitivity_res,
        "timings_sec": {
            "cov_precompute_sec": cov_sec,
            "total_sec": round(time.perf_counter() - t0, 3),
        },
    }


def run_hybrid_synthetic_e2e(
    cohorts: Dict[str, CohortData],
    output_path: Path,
    checkpoint_path: Optional[Path] = None,
    n_boot: int = 50,
    seed: int = DEFAULT_RANDOM_STATE,
    failing_config_ids: Optional[Set[str]] = None,
    progress_fn: Optional[Callable[[str], None]] = print,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """
    Test-only entry point for synthetic end-to-end verification.
    Refuses any real data path under NeuroADHD/data or the real CC200 archive.
    """
    for p in (output_path, checkpoint_path):
        if p is not None:
            p_str = str(p.resolve()) if p.is_absolute() else str(p)
            if "NeuroADHD/data" in p_str or "ADHD200_CC200_TCs_filtfix" in p_str:
                raise ValueError(f"Synthetic E2E refuses real data path: {p}")

    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing results file: {output_path}")

    results = run_full_hybrid_analysis(
        cohorts=cohorts,
        n_boot=n_boot,
        seed=seed,
        checkpoint_path=checkpoint_path,
        failing_config_ids=failing_config_ids,
        progress_fn=progress_fn,
        n_workers=n_workers,
    )
    write_results_once(output_path, results)
    return results


def run_hybrid_rehearsal(
    data_root: Path = Path("NeuroADHD/data/athena"),
    cache_path: Optional[Path] = Path("NeuroADHD/data/athena/features/exploratory_label_free_cache.npz"),
    rehearsal_results_path: Path = Path("NeuroADHD/data/athena/results/rehearsal_hybrid_results.json"),
    rehearsal_checkpoint_path: Path = Path("NeuroADHD/data/athena/results/rehearsal_hybrid_checkpoint.json"),
    n_boot: int = 50,
    seed: int = DEFAULT_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Full-pipeline crash/runtime rehearsal on REAL label-free arrays with SYNTHETIC labels
    (stratified 45% positive per institution). Reads zero real DX labels; writes ONLY rehearsal_hybrid_*
    artifacts inside git-ignored NeuroADHD/data/athena/results/.
    """
    for p in (rehearsal_results_path, rehearsal_checkpoint_path):
        if "exploratory_" in p.name or "hybrid_results" == p.stem:
            raise ValueError(f"Rehearsal refuses non-rehearsal output path: {p}")

    for p in (rehearsal_results_path, rehearsal_checkpoint_path):
        if p.exists():
            p.unlink()

    stages: Dict[str, str] = {}
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    inputs = load_label_free_inputs(data_root=data_root, cache_path=cache_path, force_rebuild=False)
    timings["load_label_free_cache_sec"] = round(time.perf_counter() - t0, 3)
    stages["load_label_free_inputs"] = "PASS"

    rng = np.random.default_rng(seed)
    syn_labels_r1 = np.zeros(len(inputs.subject_ids), dtype=np.int64)
    for site in sorted(set(inputs.institutions)):
        s_idx = np.where(inputs.institutions == site)[0]
        n_pos = max(1, int(round(0.45 * len(s_idx))))
        y_site = np.array([1] * n_pos + [0] * (len(s_idx) - n_pos), dtype=np.int64)
        rng.shuffle(y_site)
        syn_labels_r1[s_idx] = y_site
    sid_to_syn = {str(sid): int(y) for sid, y in zip(inputs.subject_ids, syn_labels_r1)}
    syn_labels_mr = np.array([sid_to_syn[str(sid)] for sid in inputs.multirun_subject_ids], dtype=np.int64)

    t1 = time.perf_counter()
    cohorts = build_cohorts(inputs, syn_labels_r1, syn_labels_mr)
    timings["build_cohorts_sec"] = round(time.perf_counter() - t1, 3)
    stages["build_cohorts"] = "PASS"

    captured_warnings: List[str] = []
    t2 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        results = run_full_hybrid_analysis(
            cohorts=cohorts,
            n_boot=n_boot,
            seed=seed,
            checkpoint_path=rehearsal_checkpoint_path,
            progress_fn=lambda msg: print(f"[rehearsal] {msg}", file=sys.stderr, flush=True),
            n_workers=1,
        )
        for w in w_list:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")
    timings["run_full_hybrid_analysis_sec"] = round(time.perf_counter() - t2, 3)
    stages["run_full_hybrid_analysis"] = "PASS"

    write_results_once(rehearsal_results_path, results)
    stages["write_rehearsal_results"] = "PASS"

    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    parent_mb = round(ru_self.ru_maxrss / div, 2)
    child_mb = round(ru_child.ru_maxrss / div, 2)

    warn_counts: Dict[str, int] = defaultdict(int)
    for w_str in captured_warnings:
        warn_counts[w_str.split(":", 1)[0]] += 1

    # Extrapolate fixed fit cost + linear bootstrap scaling from rehearsal n_boot -> 2000
    t_564 = results["primary_564"]["timings_sec"]
    t_620 = results["sensitivity_analyses"]["all_620"]["timings_sec"]
    boot_scale = float(DEFAULT_BOOTSTRAP_B) / float(max(1, n_boot))
    est_564_sec = (
        t_564["tangent_precompute_sec"]
        + t_564["nested_loio_sec"]
        + t_564["bootstrap_sec"] * boot_scale
    )
    est_620_sec = (
        t_620["tangent_precompute_sec"]
        + t_620["nested_loio_sec"]
        + t_620["bootstrap_sec"] * boot_scale
    )
    est_total_sec = (
        results["timings_sec"]["cov_precompute_sec"]
        + est_564_sec
        + est_620_sec
    )

    return {
        "rehearsal_status": "PASS",
        "stages": stages,
        "n_boot_rehearsal": n_boot,
        "n_workers": 1,
        "failed_configs_primary": results["primary_564"]["failed_configs"],
        "failed_configs_all620": results["sensitivity_analyses"]["all_620"]["failed_configs"],
        "convergence_warnings_primary_by_config": results["primary_564"]["convergence_warnings_by_config"],
        "convergence_warnings_primary_by_fold": results["primary_564"]["convergence_warnings_by_fold"],
        "convergence_warnings_all620_by_config": results["sensitivity_analyses"]["all_620"]["convergence_warnings_by_config"],
        "convergence_warnings_all620_by_fold": results["sensitivity_analyses"]["all_620"]["convergence_warnings_by_fold"],
        "warning_counts_by_category": dict(warn_counts),
        "total_warnings": len(captured_warnings),
        "peak_rss_mb": parent_mb,
        "child_max_rss_mb": child_mb,
        "timings_sec": timings,
        "phase_timings": {
            "cov_precompute_sec": results["timings_sec"]["cov_precompute_sec"],
            "primary_564": t_564,
            "all_620": t_620,
        },
        "extrapolated_estimate_for_n_boot_2000": {
            "note": "ESTIMATE extrapolated from rehearsal timings (fixed fit/cache + linear bootstrap scaling to n_boot=2000)",
            "primary_564_est_sec": round(est_564_sec, 1),
            "all_620_est_sec": round(est_620_sec, 1),
            "total_est_sec": round(est_total_sec, 1),
            "total_est_min": round(est_total_sec / 60.0, 2),
        },
        "rehearsal_results_path": str(rehearsal_results_path),
        "rehearsal_checkpoint_path": str(rehearsal_checkpoint_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exploratory Hybrid & Class-Balanced Nested LOIO Runner (Guarded)."
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify label-free inputs exist without reading labels.",
    )
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="Run full nested pipeline rehearsal on real label-free cache with synthetic labels.",
    )
    parser.add_argument(
        "--execute-real",
        action="store_true",
        help="Explicit authorization to read real labels. Requires 'hybrid-frozen' Git tag.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=DEFAULT_BOOTSTRAP_B,
        help=f"Bootstrap resamples for 95%% CIs (default: {DEFAULT_BOOTSTRAP_B}).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="Worker count (fixed at 1 for 8 GiB RAM safety).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("NeuroADHD/data/athena/results/hybrid_results.json"),
        help="Write-once output JSON path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("NeuroADHD/data/athena/results/hybrid_checkpoint.json"),
        help="Null-only checkpoint path.",
    )
    args = parser.parse_args()

    if args.preflight:
        summary = run_preflight()
        print("Preflight passed (no label columns read):", json.dumps(summary))
        return

    if args.rehearsal:
        report = run_hybrid_rehearsal(
            n_boot=min(args.n_boot, 50) if args.n_boot == DEFAULT_BOOTSTRAP_B else args.n_boot,
            seed=DEFAULT_RANDOM_STATE,
        )
        print(json.dumps(report, indent=2))
        return

    enforce_hybrid_guards(execute_real=args.execute_real, tag_name=REQUIRED_FREEZE_TAG)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing results file: {args.output}")

    data_root = Path("NeuroADHD/data/athena")
    inputs = load_label_free_inputs(data_root=data_root)
    phenotypes_tsv = data_root / "phenotypes" / "adhd200_preprocessed_phenotypics.tsv"
    labels_rest1 = load_labels_last(phenotypes_tsv, inputs.subject_ids)
    labels_multirun = load_labels_last(phenotypes_tsv, inputs.multirun_subject_ids)
    cohorts = build_cohorts(inputs, labels_rest1, labels_multirun)

    results = run_full_hybrid_analysis(
        cohorts=cohorts,
        n_boot=args.n_boot,
        seed=DEFAULT_RANDOM_STATE,
        checkpoint_path=args.checkpoint,
        progress_fn=print,
        n_workers=1,
    )
    write_results_once(args.output, results)
    print("Hybrid exploratory analysis complete. Results written.")


if __name__ == "__main__":
    main()
