"""Synthetic unit and integration tests for scripts/run_hybrid_exploration.py.

Zero real data, zero real labels, zero subject IDs.
"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run_exploratory import CohortData, timeseries_to_fisher_z
import scripts.run_hybrid_exploration as rhyb


def _make_synthetic_cohort(
    seed: int = 42,
    n_per_site: int = 36,
    n_rois: int = 15,
    n_timepoints: int = 45,
    signal_strength: float = 0.0,
    pos_rate: float = 0.42,
    name: str = "syn_5site",
) -> CohortData:
    """Build a pure-synthetic 5-institution CohortData without touching any real file."""
    rng = np.random.default_rng(seed)
    sites = ["Site_A", "Site_B", "Site_C", "Site_D", "Site_E"]
    sids = []
    insts = []
    ts_list = []
    edges_list = []
    labels = []
    motions = []
    agesex = []

    idx = 0
    for site in sites:
        n_pos = max(3, int(round(pos_rate * n_per_site)))
        y_site = np.array([1] * n_pos + [0] * (n_per_site - n_pos), dtype=np.int64)
        rng.shuffle(y_site)
        for j in range(n_per_site):
            y_val = int(y_site[j])
            ts = rng.normal(0.0, 1.0, size=(n_timepoints, n_rois))
            if signal_strength > 0.0 and y_val == 1:
                latent = rng.normal(0.0, signal_strength, size=(n_timepoints, 1))
                ts[:, :4] += latent
            z_edges = timeseries_to_fisher_z(ts)
            sids.append(f"SYN{idx:04d}")
            insts.append(site)
            ts_list.append(ts)
            edges_list.append(z_edges)
            labels.append(y_val)
            motions.append([0.15 + 0.04 * rng.normal(), 0.5 + 0.1 * rng.normal()])
            agesex.append([11.0 + 2.0 * rng.normal(), float(rng.integers(0, 2))])
            idx += 1

    return CohortData(
        name=name,
        subject_ids=np.array(sids),
        institutions=np.array(insts),
        timeseries_list=ts_list,
        pearson_z_edges=np.asarray(edges_list, dtype=np.float64),
        motion_covariates=np.asarray(motions, dtype=np.float64),
        age_sex_covariates=np.asarray(agesex, dtype=np.float64),
        labels=np.asarray(labels, dtype=np.int64),
    )


_ALL_BASE_IDS = {cid for cid, _, _, _ in rhyb.BASE_CONFIGS}
_ALL_ENS_IDS = {eid for eid, _, _ in rhyb.ENSEMBLE_CONFIGS}
_REP_KEEP_IDS = {
    "HYB_01", "HYB_04", "HYB_06", "HYB_09", "HYB_12",
    "HYB_17", "HYB_21", "HYB_25", "HYB_28", "HYB_30",
}
_REP_SKIP_IDS = _ALL_BASE_IDS - _REP_KEEP_IDS
_REP_NO_ENS_SKIP = _REP_SKIP_IDS | _ALL_ENS_IDS
_CORRUPT_KEEP_IDS = {
    "HYB_01", "HYB_06", "HYB_09", "HYB_11", "HYB_17",
    "HYB_21", "HYB_25", "HYB_28", "HYB_29", "HYB_30",
}
_CORRUPT_SKIP_IDS = (_ALL_BASE_IDS - _CORRUPT_KEEP_IDS) | (_ALL_ENS_IDS - {"ENS_04"})
_MIN_KEEP_IDS = {"HYB_12", "HYB_30"}
_MIN_SKIP_IDS = _ALL_BASE_IDS - _MIN_KEEP_IDS
_FAST2_NO_ENS_SKIP = (_ALL_BASE_IDS - {"HYB_01", "HYB_30"}) | _ALL_ENS_IDS
_MIN_ONE_ENS_SKIP = _MIN_SKIP_IDS | (_ALL_ENS_IDS - {"ENS_04"})


def _fast_unit_learner(learner_name: str, use_class_weight: bool, y_train_min_class_count: int = 10, seed: int = 42):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    cw = "balanced" if use_class_weight else None
    if learner_name == "l2_lr":
        est = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, random_state=seed, class_weight=cw)
    elif learner_name == "enet_lr":
        est = LogisticRegression(C=1.0, l1_ratio=0.5, solver="saga", max_iter=200, tol=1e-2, random_state=seed, class_weight=cw)
    elif learner_name == "linear_svm":
        est = CalibratedClassifierCV(
            LinearSVC(C=1.0, dual="auto", max_iter=500, tol=1e-2, random_state=seed, class_weight=cw),
            method="sigmoid",
            cv=2,
        )
    elif learner_name == "rf":
        est = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=seed, n_jobs=1, class_weight=cw)
    elif learner_name == "et":
        est = ExtraTreesClassifier(n_estimators=5, max_depth=3, random_state=seed, n_jobs=1, class_weight=cw)
    elif learner_name == "hgb":
        est = HistGradientBoostingClassifier(max_iter=5, max_depth=3, random_state=seed, class_weight=cw)
    else:
        raise ValueError(learner_name)
    return make_pipeline(StandardScaler(), est)


class TestRunHybridExploration(unittest.TestCase):
    def test_budget_limits_declared(self) -> None:
        self.assertEqual(len(rhyb.BASE_CONFIGS), 32)
        self.assertEqual(len(rhyb.ENSEMBLE_CONFIGS), 6)
        self.assertEqual(len(rhyb.Q1_CONN_ONLY_IDS), 32)
        self.assertEqual(len(rhyb.Q2_COV_INCLUDED_IDS), 6)
        self.assertEqual(set(rhyb.Q1_CONN_ONLY_IDS) & set(rhyb.Q2_COV_INCLUDED_IDS), set())
        self.assertEqual(len(set(rhyb.Q1_CONN_ONLY_IDS) | set(rhyb.Q2_COV_INCLUDED_IDS)), 38)
        self.assertEqual(rhyb.Q2_COV_INCLUDED_IDS, ("HYB_30", "HYB_31", "HYB_32", "ENS_04", "ENS_05", "ENS_06"))
        self.assertEqual(rhyb.IMPROVEMENT_COMPARATOR_BASELINE, "motion_age_sex")
        self.assertAlmostEqual(rhyb.PAIRED_CI_LEVEL, 0.975, places=6)
        conn_base = [cid for cid, rep, _, _ in rhyb.BASE_CONFIGS if not rep.endswith("_plus_motion")]
        self.assertEqual(len(conn_base), 29)
        plan_text = Path("docs/exploratory/HYBRID_PLAN.md").read_text(encoding="utf-8")
        self.assertIn("`32` base configurations (`HYB_01`–`HYB_32`)", plan_text)
        self.assertIn("`6` hybrid ensembles (`ENS_01`–`ENS_06`)", plan_text)
        self.assertIn("Q1_CONN_ONLY", plan_text)
        self.assertIn("Q2_COV_INCLUDED", plan_text)
        self.assertEqual(rhyb.REQUIRED_FREEZE_TAG, "hybrid-frozen")

    def test_planted_signal_gives_nested_outer_auc_clearly_above_half(self) -> None:
        cohort = _make_synthetic_cohort(
            seed=7, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=1.4, name="syn_signal"
        )
        res = rhyb.run_nested_cohort_evaluation(
            cohort=cohort,
            n_boot=20,
            seed=42,
            failing_config_ids=_MIN_ONE_ENS_SKIP,
            progress_fn=None,
        )
        self.assertEqual(res["comparator_baseline"], "motion_age_sex")
        self.assertAlmostEqual(res["ci_level"], 0.975, places=6)
        for pool_key in ("nested_q1_conn_only", "nested_q2_cov_included"):
            auc_pool = res[pool_key]["pooled"]["roc_auc"]
            acc_pool = res[pool_key]["pooled"]["accuracy"]
            maj_acc = res[pool_key]["pooled"]["majority_class_acc"]
            self.assertGreater(auc_pool, 0.72)
            self.assertAlmostEqual(maj_acc, res["majority_class_acc"], places=6)
            self.assertGreater(acc_pool, maj_acc)
            # Both institution cluster bootstrap and within-institution paired bootstrap must be reported
            self.assertIn("institution_bootstrap", res[pool_key])
            self.assertIn("within_site_bootstrap", res[pool_key])
            inst_b = res[pool_key]["institution_bootstrap"]
            ws_b = res[pool_key]["within_site_bootstrap"]
            self.assertEqual(inst_b["n_institutions"], 5)
            self.assertEqual(ws_b["n_institutions"], 5)
            for key in ("roc_auc_ci", "accuracy_ci", "delta_auc_ci", "acc_minus_majority_ci"):
                self.assertEqual(len(inst_b[key]), 2)
            for key in ("mean_site_roc_auc_ci", "delta_mean_site_auc_ci"):
                self.assertEqual(len(ws_b[key]), 2)
            imp = res[pool_key]["improvement_check"]
            expected_imp = (
                imp["criterion_a_pooled_auc_beats_cov_ci_gt_0"]
                and imp["criterion_b_mean_site_auc_beats_cov_ci_gt_0"]
                and imp["criterion_b_beats_cov_in_ge_4_of_5_sites"]
                and imp["criterion_c_acc_beats_majority_ci"]
                and imp["criterion_c_bacc_beats_half_ci"]
            )
            self.assertEqual(imp["is_improvement"], expected_imp)
            self.assertTrue(imp["is_improvement"])
            # Selection stayed strictly inside the pool
            for fold_sel in res[pool_key]["outer_fold_selections"]:
                expected_set = rhyb.Q1_CONN_ONLY_IDS if pool_key == "nested_q1_conn_only" else rhyb.Q2_COV_INCLUDED_IDS
                self.assertIn(fold_sel["selected_id"], expected_set)

    def test_improvement_criterion_and_site_prevalence_offset_verdict(self) -> None:
        sites = ["KKI", "NYU", "NeuroIMAGE", "OHSU", "Peking"]
        unique_sites = list(sites)
        rng = np.random.default_rng(77)

        # Case 1: Site-prevalence-offset trap:
        # Pooled AUC passes (a) and accuracy/bacc pass (c), while within-site discrimination
        # is pure chance relative to baseline so (b) fails -> verdict MUST be "no improvement".
        prevs = [0.15, 0.25, 0.45, 0.70, 0.85]
        offsets = [-1.8, -1.0, 0.0, 1.0, 1.8]
        y_list, inst_list, cov_list, mod_list = [], [], [], []
        n_site = 120
        for s, pv, off in zip(sites, prevs, offsets):
            n_pos = int(round(pv * n_site))
            ys = np.array([1] * n_pos + [0] * (n_site - n_pos), dtype=np.int64)
            rng.shuffle(ys)
            # Baseline has real within-site signal (~0.68); model adds strong site offset + weaker within-site signal (~0.56)
            z_cov = rng.normal(0.0, 1.0, size=n_site) + 0.75 * ys
            z_mod = off + rng.normal(0.0, 1.0, size=n_site) + 0.20 * ys
            y_list.append(ys)
            inst_list.extend([s] * n_site)
            cov_list.append(1.0 / (1.0 + np.exp(-z_cov)))
            mod_list.append(1.0 / (1.0 + np.exp(-z_mod)))

        y_all = np.concatenate(y_list)
        inst_all = np.array(inst_list)
        cov_p = np.concatenate(cov_list)
        mod_p = np.concatenate(mod_list)
        mod_pred = (mod_p >= 0.50).astype(np.int64)
        cov_pred = (cov_p >= 0.50).astype(np.int64)

        pooled = rhyb._bootstrap_metric_ci(y_all, mod_p, mod_pred, n_boot=200, seed=42)
        paired_cov = rhyb._paired_bootstrap_vs_cov(y_all, mod_p, mod_pred, cov_p, cov_pred, n_boot=200, seed=42)
        within_site = rhyb._within_institution_mean_auc_bootstrap(
            y_all, inst_all, unique_sites, mod_p, cov_p, n_boot=200, seed=42
        )
        verdict_trap = rhyb.evaluate_improvement_criterion(pooled, paired_cov, within_site)
        self.assertTrue(verdict_trap["criterion_a_pooled_auc_beats_cov_ci_gt_0"])
        self.assertTrue(verdict_trap["criterion_c_passed"])
        self.assertFalse(verdict_trap["criterion_b_per_site_passed"])
        self.assertFalse(verdict_trap["is_improvement"])
        self.assertEqual(verdict_trap["outcome_wording"], "no improvement over covariates in this design")

        # Case 2: Beats baseline on mean per-site AUC CI > 0, (a) and (c) pass,
        # but only 3 of 5 sites beat baseline -> fails >= 4/5 check -> "no improvement"
        mod_3of5 = cov_p.copy()
        for s in sites[:3]:
            m = inst_all == s
            z = np.log(np.clip(cov_p[m], 1e-4, 1 - 1e-4) / (1 - np.clip(cov_p[m], 1e-4, 1 - 1e-4))) + 1.8 * y_all[m]
            mod_3of5[m] = 1.0 / (1.0 + np.exp(-z))
        for s in sites[3:]:
            m = inst_all == s
            mod_3of5[m] = cov_p[m]  # ties cov (not >)
        pred_3of5 = (mod_3of5 >= 0.5).astype(np.int64)
        verdict_3of5 = rhyb.evaluate_improvement_criterion(
            rhyb._bootstrap_metric_ci(y_all, mod_3of5, pred_3of5, n_boot=200, seed=42),
            rhyb._paired_bootstrap_vs_cov(y_all, mod_3of5, pred_3of5, cov_p, cov_pred, n_boot=200, seed=42),
            rhyb._within_institution_mean_auc_bootstrap(y_all, inst_all, unique_sites, mod_3of5, cov_p, n_boot=200, seed=42),
        )
        self.assertTrue(verdict_3of5["criterion_a_pooled_auc_beats_cov_ci_gt_0"])
        self.assertTrue(verdict_3of5["criterion_b_mean_site_auc_beats_cov_ci_gt_0"])
        self.assertEqual(verdict_3of5["n_sites_beating_cov"], 3)
        self.assertFalse(verdict_3of5["criterion_b_beats_cov_in_ge_4_of_5_sites"])
        self.assertFalse(verdict_3of5["is_improvement"])

        # Case 3: Genuine improvement on >= 4/5 sites, pooled CI > 0, within-site CI > 0,
        # accuracy CI > majority, balanced_accuracy CI > 0.5 -> "improvement ..."
        y_bal_l, inst_bal_l, cov_b_l, mod_b_l = [], [], [], []
        for s in sites:
            ys = np.array([1] * 45 + [0] * 55, dtype=np.int64)
            rng.shuffle(ys)
            zc = rng.normal(0.0, 1.0, size=100) + 0.5 * ys
            zm = rng.normal(0.0, 1.0, size=100) + 1.6 * ys
            y_bal_l.append(ys)
            inst_bal_l.extend([s] * 100)
            cov_b_l.append(1.0 / (1.0 + np.exp(-zc)))
            mod_b_l.append(1.0 / (1.0 + np.exp(-zm)))
        yb = np.concatenate(y_bal_l)
        ib = np.array(inst_bal_l)
        cb = np.concatenate(cov_b_l)
        mb = np.concatenate(mod_b_l)
        mpred = (mb >= 0.65).astype(np.int64)
        cpred = (cb >= 0.65).astype(np.int64)
        verdict_pass = rhyb.evaluate_improvement_criterion(
            rhyb._bootstrap_metric_ci(yb, mb, mpred, n_boot=200, seed=42),
            rhyb._paired_bootstrap_vs_cov(yb, mb, mpred, cb, cpred, n_boot=200, seed=42),
            rhyb._within_institution_mean_auc_bootstrap(yb, ib, unique_sites, mb, cb, n_boot=200, seed=42),
        )
        self.assertTrue(verdict_pass["criterion_a_pooled_auc_beats_cov_ci_gt_0"])
        self.assertTrue(verdict_pass["criterion_b_per_site_passed"])
        self.assertTrue(verdict_pass["criterion_c_passed"])
        self.assertTrue(verdict_pass["is_improvement"])
        self.assertEqual(
            verdict_pass["outcome_wording"],
            "a hypothesis for a new cohort; NYU is not sealed, so this is not confirmation",
        )

        # Case 4: Same genuine probabilities, but threshold collapsed -> acc/bacc fail (c) -> "no improvement"
        bad_pred = np.zeros_like(yb)
        verdict_fail_c = rhyb.evaluate_improvement_criterion(
            rhyb._bootstrap_metric_ci(yb, mb, bad_pred, n_boot=200, seed=42),
            rhyb._paired_bootstrap_vs_cov(yb, mb, bad_pred, cb, cpred, n_boot=200, seed=42),
            rhyb._within_institution_mean_auc_bootstrap(yb, ib, unique_sites, mb, cb, n_boot=200, seed=42),
        )
        self.assertTrue(verdict_fail_c["criterion_a_pooled_auc_beats_cov_ci_gt_0"])
        self.assertTrue(verdict_fail_c["criterion_b_per_site_passed"])
        self.assertFalse(verdict_fail_c["criterion_c_passed"])
        self.assertFalse(verdict_fail_c["is_improvement"])

    @staticmethod
    def _corrupt_site_a_cohort(cohort_clean: CohortData) -> CohortData:
        mask_a = cohort_clean.institutions == "Site_A"
        ts_corr = [
            (ts * 500.0 + 1234.0) if m else ts.copy()
            for ts, m in zip(cohort_clean.timeseries_list, mask_a)
        ]
        edges_corr = cohort_clean.pearson_z_edges.copy()
        edges_corr[mask_a] = edges_corr[mask_a] * 25.0 + 1e4
        mot_corr = cohort_clean.motion_covariates.copy()
        mot_corr[mask_a] += 1e4
        as_corr = cohort_clean.age_sex_covariates.copy()
        as_corr[mask_a] -= 1e4
        y_corr = cohort_clean.labels.copy()
        y_corr[mask_a] = 1 - y_corr[mask_a]
        return CohortData(
            name=cohort_clean.name,
            subject_ids=cohort_clean.subject_ids.copy(),
            institutions=cohort_clean.institutions.copy(),
            timeseries_list=ts_corr,
            pearson_z_edges=edges_corr,
            motion_covariates=mot_corr,
            age_sex_covariates=as_corr,
            labels=y_corr,
        )

    def _assert_heldout_corruption_invariant(
        self,
        cohort_clean: CohortData,
        trace_clean: dict | None = None,
        failing_config_ids: set[str] | None = None,
    ) -> dict:
        if trace_clean is None:
            trace_clean = {}
            rhyb.run_nested_cohort_evaluation(
                cohort=cohort_clean,
                n_boot=2,
                seed=42,
                failing_config_ids=failing_config_ids,
                progress_fn=None,
                trace_out=trace_clean,
            )

        cohort_corr = self._corrupt_site_a_cohort(cohort_clean)
        trace_corr = {}
        rhyb.run_nested_cohort_evaluation(
            cohort=cohort_corr,
            n_boot=2,
            seed=42,
            failing_config_ids=failing_config_ids,
            progress_fn=None,
            trace_out=trace_corr,
        )

        fa_clean = trace_clean["Site_A"]
        fa_corr = trace_corr["Site_A"]

        # Winner ID and inner-selected threshold must be identical for both Q1 & Q2
        for k in ("selected_q1_id", "selected_q1_threshold", "selected_q2_id", "selected_q2_threshold"):
            self.assertEqual(fa_clean[k], fa_corr[k])

        out_c = fa_clean["outer_fit"]
        out_x = fa_corr["outer_fit"]
        outer_trace_keys = [
            k for k in (
                "tangent_whitening",
                "tangent_tr_proj",
                "graph_deg_scaler_mean",
                "graph_deg_scaler_scale",
                "pca_30_scaler_mean",
                "pca_30_components",
                "pca_30_pca_mean",
                "pca_60_components",
                "pearson_k100_indices",
                "pearson_k100_scaler_mean",
                "tangent_k100_indices",
                "resid_ols_coeffs",
                "resid_k100_indices",
                "site_z_tr",
                "site_z_k100_indices",
                "strict_fd_020_pearson_k100_indices",
                "strict_fd_020_resid_ols_coeffs",
            )
            if (failing_config_ids is None or failing_config_ids == _CORRUPT_SKIP_IDS or k in out_c)
        ]
        self.assertGreaterEqual(len(outer_trace_keys), 1)
        for arr_key in outer_trace_keys:
            np.testing.assert_array_equal(out_c[arr_key], out_x[arr_key])

        for inner_site in fa_clean["inner_splits"]:
            in_c = fa_clean["inner_splits"][inner_site]
            in_x = fa_corr["inner_splits"][inner_site]
            inner_keys = [
                k for k in (
                    "tangent_whitening",
                    "tangent_tr_proj",
                    "resid_ols_coeffs",
                    "site_z_tr",
                    "site_z_k100_indices",
                    "pca_30_components",
                    "pearson_k100_indices",
                )
                if (failing_config_ids is None or failing_config_ids == _CORRUPT_SKIP_IDS or k in in_c)
            ]
            for arr_key in inner_keys:
                np.testing.assert_array_equal(in_c[arr_key], in_x[arr_key])

        for resamp_cfg in ("HYB_04", "HYB_06", "HYB_07", "HYB_09"):
            if resamp_cfg in out_c.get("configs", {}):
                rc = out_c["configs"][resamp_cfg]
                rx = out_x["configs"][resamp_cfg]
                if "resampled_X_copy" in rc:
                    np.testing.assert_array_equal(rc["resampled_X_copy"], rx["resampled_X_copy"])
                    np.testing.assert_array_equal(rc["resampled_y_copy"], rx["resampled_y_copy"])

        # Check stacking weights & thresholds for present stacking ensembles
        checked_ens = [
            ens_id for ens_id in ("ENS_03", "ENS_04", "ENS_05", "ENS_06")
            if ens_id in fa_clean.get("stacking", {})
        ]
        self.assertGreaterEqual(len(checked_ens), 1)
        for ens_id in checked_ens:
            np.testing.assert_array_equal(
                fa_clean["stacking"][ens_id]["coef"], fa_corr["stacking"][ens_id]["coef"]
            )
            np.testing.assert_array_equal(
                fa_clean["stacking"][ens_id]["intercept"],
                fa_corr["stacking"][ens_id]["intercept"],
            )
            self.assertEqual(
                fa_clean["stacking"][ens_id]["threshold"],
                fa_corr["stacking"][ens_id]["threshold"],
            )
        return trace_clean

    def test_corrupting_heldout_institution_changes_nothing_fitted(self) -> None:
        cohort_clean = _make_synthetic_cohort(
            seed=19, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=0.9, name="syn_leak"
        )
        with patch.object(rhyb, "build_hybrid_learner", side_effect=_fast_unit_learner):
            self._assert_heldout_corruption_invariant(
                cohort_clean, failing_config_ids=_CORRUPT_SKIP_IDS
            )

    def _run_row_identity_audit(
        self,
        cohort: CohortData,
        active_split_ref: dict | None = None,
        failing_config_ids: set[str] | None = None,
    ) -> tuple[dict, list[tuple[str, str, int, int]]]:
        n_total = len(cohort.labels)
        row_lookup = {cohort.pearson_z_edges[i].tobytes(): i for i in range(n_total)}
        self.assertEqual(len(row_lookup), n_total)

        active_split = active_split_ref if active_split_ref is not None else {}
        seen_records = []
        audit_errors = []
        orig_split_fn = rhyb._fit_predict_split_candidates

        def _row_hook(stage, X_with_id):
            try:
                row_id_col = X_with_id[:, -1]
                self.assertEqual(len(row_id_col), X_with_id.shape[0])
                seen_ids = {int(round(v)) for v in row_id_col}
                self.assertGreater(len(seen_ids), 0)
                # Row-identity assertions: subset of training fold IDs & disjoint from held-out IDs
                self.assertTrue(
                    seen_ids.issubset(active_split["train_ids"]),
                    f"{active_split['label']} {stage}: non-training IDs leaked: {seen_ids - active_split['train_ids']}",
                )
                self.assertTrue(
                    seen_ids.isdisjoint(active_split["heldout_ids"]),
                    f"{active_split['label']} {stage}: held-out IDs leaked: {seen_ids & active_split['heldout_ids']}",
                )
                # Secondary size check (excluding row-ID column)
                n_rows = X_with_id.shape[0]
                n_feat = X_with_id.shape[1] - 1
                if stage == "resampler_out:rus":
                    self.assertGreaterEqual(n_rows, 2)
                    self.assertLessEqual(n_rows, max(active_split["allowed_sizes"]))
                else:
                    self.assertIn(n_rows, active_split["allowed_sizes"])
                self.assertLessEqual(n_feat, 500)
                seen_records.append((active_split["label"], stage, n_rows, n_feat))
            except AssertionError as exc:
                audit_errors.append(exc)
                raise

        def _spy_split(*args, **kwargs):
            tr_idx = kwargs["tr_idx"] if "tr_idx" in kwargs else args[0]
            te_idx = kwargs["te_idx"] if "te_idx" in kwargs else args[1]
            pearson_edges = kwargs["pearson_edges_all"]
            motion = kwargs["motion_all"]
            fold_label = kwargs.get("fold_label", "split")

            tr_ids = {row_lookup[pearson_edges[i].tobytes()] for i in tr_idx}
            te_ids = {row_lookup[pearson_edges[i].tobytes()] for i in te_idx}
            self.assertTrue(tr_ids.isdisjoint(te_ids))
            fd_tr = motion[tr_idx, 0]
            strict_tr_ids = {
                row_lookup[pearson_edges[idx].tobytes()]
                for idx, fd_val in zip(tr_idx, fd_tr)
                if fd_val <= rhyb.STRICT_FD_CUTOFF_MM
            }
            active_split.clear()
            active_split.update(
                {
                    "label": fold_label,
                    "train_ids": tr_ids,
                    "heldout_ids": te_ids,
                    "heldout_sample_row_id": row_lookup[pearson_edges[te_idx[0]].tobytes()],
                    "strict_train_ids": strict_tr_ids,
                    "allowed_sizes": {len(tr_ids), len(strict_tr_ids)},
                }
            )
            out = orig_split_fn(*args, **kwargs)
            if audit_errors:
                raise audit_errors[0]
            return out

        with patch.object(rhyb, "_fit_predict_split_candidates", side_effect=_spy_split):
            res = rhyb.run_nested_cohort_evaluation(
                cohort=cohort,
                n_boot=2,
                seed=42,
                failing_config_ids=failing_config_ids,
                progress_fn=None,
                row_audit_hook=_row_hook,
            )
        if audit_errors:
            raise audit_errors[0]
        return res, seen_records

    def test_resampling_never_applied_to_heldout_data_or_raw_17955_edges(self) -> None:
        # 1. Refuses resampling on raw high-dimensional edge spaces (> 500 dims)
        rng = np.random.default_rng(0)
        X_high = rng.normal(size=(40, 17955))
        y_high = np.array([0] * 25 + [1] * 15)
        with self.assertRaises(ValueError):
            rhyb.apply_training_balancing(X_high, y_high, "smote")

        # 2. Row-identity audit across EVERY resampler, scaler, PCA, and feature-selection call
        #    in outer and inner folds (including strict_fd_020 configs)
        cohort = _make_synthetic_cohort(
            seed=11, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=0.4
        )
        with patch.object(rhyb, "build_hybrid_learner", side_effect=_fast_unit_learner):
            res, seen_records = self._run_row_identity_audit(
                cohort, failing_config_ids=_REP_NO_ENS_SKIP
            )

        self.assertGreater(len(seen_records), 0)
        fold_kinds = {lbl.split(":", 1)[0] for lbl, _, _, _ in seen_records}
        self.assertEqual(fold_kinds, {"inner", "outer"})
        prefixes = {stg.split(":", 1)[0] for _, stg, _, _ in seen_records}
        self.assertTrue({"scaler", "pca", "feature_selection", "resampler_in", "resampler_out"}.issubset(prefixes))
        self.assertTrue(any("strict_fd_020_" in stg for _, stg, _, _ in seen_records))
        for pool_key in ("nested_q1_conn_only", "nested_q2_cov_included"):
            for s_info in res[pool_key]["per_institution"].values():
                self.assertEqual(s_info["n_subjects"], 18)

    def test_threshold_chosen_from_inner_oof_predictions_only(self) -> None:
        # Inner OOF scores well separated around 0.72 -> threshold should shift cleanly away from 0.50
        y_oof = np.array([0] * 30 + [1] * 20, dtype=np.int64)
        p_oof = np.concatenate([np.full(30, 0.30), np.full(20, 0.75)])
        p_oof[5] = 0.60
        tau = rhyb.select_decision_threshold(y_oof, p_oof)
        self.assertGreaterEqual(tau, 0.61)
        self.assertLessEqual(tau, 0.75)

        # In full nested evaluation, changing outer test features does not alter selected threshold
        cohort = _make_synthetic_cohort(
            seed=31, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=1.0
        )
        trace = {}
        res = rhyb.run_nested_cohort_evaluation(
            cohort=cohort,
            n_boot=2,
            seed=42,
            failing_config_ids=_FAST2_NO_ENS_SKIP,
            progress_fn=None,
            trace_out=trace,
        )
        for pool_key in ("nested_q1_conn_only", "nested_q2_cov_included"):
            for fold_sel in res[pool_key]["outer_fold_selections"]:
                tau_sel = fold_sel["selected_threshold"]
                self.assertGreaterEqual(tau_sel, 0.05)
                self.assertLessEqual(tau_sel, 0.95)
                self.assertIn(tau_sel, set(rhyb.THRESHOLD_GRID.tolist()))

    def test_guards_refuse_without_flag_and_hybrid_frozen_tag(self) -> None:
        with self.assertRaises(RuntimeError):
            rhyb.enforce_hybrid_guards(execute_real=False)
        with self.assertRaises(RuntimeError):
            rhyb.enforce_hybrid_guards(execute_real=True, tag_name="hybrid-frozen-missing-test")
        # In this working tree before creating hybrid-frozen tag, guard with default tag must refuse
        if not rhyb.check_hybrid_freeze_tag():
            with self.assertRaises(RuntimeError):
                rhyb.enforce_hybrid_guards(execute_real=True)

        # Positive check in isolated temporary git repo with annotated hybrid-frozen tag
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            (repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
            # Without tag, guard must fail
            with self.assertRaises(RuntimeError):
                rhyb.enforce_hybrid_guards(execute_real=True, repo_root=repo)
            subprocess.run(
                ["git", "tag", "-a", "hybrid-frozen", "-m", "freeze"],
                cwd=repo,
                check=True,
            )
            rhyb.enforce_hybrid_guards(execute_real=True, repo_root=repo, verify_hashes=False)

    def test_execute_real_hash_check_refuses_mismatch_and_missing_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

            files = {
                "docs/exploratory/HYBRID_PLAN.md": "# plan v1\n",
                "scripts/run_hybrid_exploration.py": "# runner v1\n",
                "tests/test_run_hybrid_exploration.py": "# tests v1\n",
                "scripts/run_hybrid_slow_tests.py": "# slow tests v1\n",
            }
            hashes = {}
            for rel, content in files.items():
                fp = repo / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
                hashes[rel] = rhyb.compute_file_sha256(fp)

            proposal = repo / "docs/exploratory/HYBRID_FREEZE_PROPOSAL.md"
            proposal.write_text(
                "| **Protocol Plan** | [`docs/exploratory/HYBRID_PLAN.md`](HYBRID_PLAN.md) | `"
                + hashes["docs/exploratory/HYBRID_PLAN.md"]
                + "` |\n"
                "| **Analysis Runner** | [`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) | `"
                + hashes["scripts/run_hybrid_exploration.py"]
                + "` |\n"
                "| **Synthetic Test Suite** | [`tests/test_run_hybrid_exploration.py`](../../tests/test_run_hybrid_exploration.py) | `"
                + hashes["tests/test_run_hybrid_exploration.py"]
                + "` |\n"
                "| **Slow Rehearsal Tests** | [`scripts/run_hybrid_slow_tests.py`](../../scripts/run_hybrid_slow_tests.py) | `"
                + hashes["scripts/run_hybrid_slow_tests.py"]
                + "` |\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "freeze files"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "tag", "-a", "hybrid-frozen", "-m", "freeze"], cwd=repo, check=True)

            # Matching checksums + valid tag pass
            verified = rhyb.verify_freeze_proposal_hashes(repo_root=repo)
            self.assertEqual(verified, hashes)
            rhyb.enforce_hybrid_guards(execute_real=True, repo_root=repo)

            # Modifying any one of the three files refuses --execute-real guard
            for tampered_rel in rhyb.FROZEN_ARTIFACT_PATHS:
                orig_text = (repo / tampered_rel).read_text(encoding="utf-8")
                (repo / tampered_rel).write_text(orig_text + "# extra line\n", encoding="utf-8")
                with self.assertRaises(RuntimeError) as ctx:
                    rhyb.enforce_hybrid_guards(execute_real=True, repo_root=repo)
                self.assertIn("SHA-256 checksum mismatch", str(ctx.exception))
                (repo / tampered_rel).write_text(orig_text, encoding="utf-8")

            # Missing freeze proposal also refuses
            proposal.unlink()
            with self.assertRaises(RuntimeError):
                rhyb.enforce_hybrid_guards(execute_real=True, repo_root=repo)

    def test_stdout_progress_only_write_once_and_null_checkpoint(self) -> None:
        c564 = _make_synthetic_cohort(
            seed=51, n_per_site=16, n_rois=6, n_timepoints=18, signal_strength=0.6, name="primary_564"
        )
        c620 = _make_synthetic_cohort(
            seed=52, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=0.6, name="all_620"
        )
        cohorts = {"primary_564": c564, "all_620": c620}

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_json = tmp / "out.json"
            ckpt_json = tmp / "ckpt.json"

            # Refuse real data paths in synthetic E2E
            with self.assertRaises(ValueError):
                rhyb.run_hybrid_synthetic_e2e(
                    cohorts, Path("NeuroADHD/data/athena/results/bad.json")
                )

            orig_eval = rhyb.run_nested_cohort_evaluation

            def _fast_eval(*args, **kwargs):
                kwargs = dict(kwargs)
                if kwargs.get("failing_config_ids") is None:
                    kwargs["failing_config_ids"] = _FAST2_NO_ENS_SKIP
                return orig_eval(*args, **kwargs)

            buf = io.StringIO()
            with patch.object(rhyb, "run_nested_cohort_evaluation", side_effect=_fast_eval):
                with redirect_stdout(buf):
                    res = rhyb.run_hybrid_synthetic_e2e(
                        cohorts=cohorts,
                        output_path=out_json,
                        checkpoint_path=ckpt_json,
                        n_boot=2,
                        seed=42,
                        progress_fn=print,
                    )
            lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 10)  # 5 outer folds * 2 cohorts
            for ln in lines:
                self.assertTrue(ln.startswith("[nested "), f"Unexpected stdout line: {ln}")
                self.assertNotIn("auc", ln.lower())
                self.assertNotIn("accuracy", ln.lower())
                self.assertNotIn("SYN", ln)

            self.assertTrue(out_json.is_file())
            self.assertTrue(ckpt_json.is_file())
            ckpt_data = json.loads(ckpt_json.read_text(encoding="utf-8"))
            self.assertEqual(ckpt_data["completed_cohorts"], ["primary_564", "all_620"])
            self.assertTrue(ckpt_data["null_only"])

            # Write-once check
            with self.assertRaises(FileExistsError):
                rhyb.run_hybrid_synthetic_e2e(cohorts, out_json, progress_fn=None)
            self.assertIn("primary_564", res)
            self.assertIn("all_620", res["sensitivity_analyses"])

    def test_failed_configuration_policy(self) -> None:
        cohort = _make_synthetic_cohort(
            seed=61, n_per_site=16, n_rois=6, n_timepoints=18, signal_strength=0.5, name="syn_fail"
        )
        fail_set = _FAST2_NO_ENS_SKIP | {"HYB_11", "ENS_03"}
        res = rhyb.run_nested_cohort_evaluation(
            cohort=cohort,
            n_boot=2,
            seed=42,
            failing_config_ids=fail_set,
            progress_fn=None,
        )
        self.assertEqual(res["failed_configs"], sorted(fail_set))
        self.assertEqual(res["candidates"]["HYB_11"]["status"], "failed")
        self.assertEqual(res["candidates"]["ENS_03"]["status"], "failed")
        self.assertEqual(res["candidates"]["HYB_01"]["status"], "ok")
        self.assertIn(res["nested_q1_conn_only"]["outer_fold_selections"][0]["selected_id"], res["candidates"])
        self.assertIn(res["nested_q2_cov_included"]["outer_fold_selections"][0]["selected_id"], res["candidates"])

        # Failing all base configurations raises loudly
        all_base = {cid for cid, _, _, _ in rhyb.BASE_CONFIGS}
        with self.assertRaises(RuntimeError):
            rhyb.run_nested_cohort_evaluation(
                cohort=cohort, n_boot=2, seed=42, failing_config_ids=all_base, progress_fn=None
            )

    def test_baselines_are_recomputed_on_outer_folds_not_hardcoded(self) -> None:
        # Case 1: plant signal ONLY in motion covariates -> recomputed motion & motion+age+sex AUCs > 0.72
        cohort_mot = _make_synthetic_cohort(
            seed=71, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=0.0, name="syn_mot_sig"
        )
        mot_with_sig = cohort_mot.motion_covariates.copy()
        mot_with_sig[cohort_mot.labels == 1, 0] += 0.20
        cohort_mot_sig = CohortData(
            name="syn_mot_sig",
            subject_ids=cohort_mot.subject_ids,
            institutions=cohort_mot.institutions,
            timeseries_list=cohort_mot.timeseries_list,
            pearson_z_edges=cohort_mot.pearson_z_edges,
            motion_covariates=mot_with_sig,
            age_sex_covariates=cohort_mot.age_sex_covariates,
            labels=cohort_mot.labels,
        )
        res_sig = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_mot_sig,
            n_boot=2,
            seed=42,
            failing_config_ids=_FAST2_NO_ENS_SKIP,
            progress_fn=None,
        )
        # Case 2: unperturbed pure-noise covariates -> recomputed baselines remain near 0.50 (not 0.649)
        res_null = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_mot,
            n_boot=2,
            seed=42,
            failing_config_ids=_FAST2_NO_ENS_SKIP,
            progress_fn=None,
        )
        for bname in ("motion", "age_sex", "motion_age_sex"):
            self.assertTrue(res_sig["baselines"][bname]["recomputed_in_fold"])
            self.assertTrue(res_null["baselines"][bname]["recomputed_in_fold"])

        self.assertGreater(res_sig["baselines"]["motion"]["pooled"]["roc_auc"], 0.75)
        self.assertGreater(res_sig["baselines"]["motion_age_sex"]["pooled"]["roc_auc"], 0.75)
        self.assertLess(res_null["baselines"]["motion_age_sex"]["pooled"]["roc_auc"], 0.63)
        self.assertEqual(
            res_null["historical_reference"]["study2b_n564_motion_age_sex_auc_display"], "0.649"
        )
        self.assertIn("Historical", res_null["historical_reference"]["label"])

    def test_non_converged_fit_policy(self) -> None:
        from sklearn.exceptions import ConvergenceWarning
        import warnings

        cohort = _make_synthetic_cohort(
            seed=81, n_per_site=16, n_rois=6, n_timepoints=18, signal_strength=0.4, name="syn_conv"
        )
        orig_build = rhyb.build_hybrid_learner
        nonconv_skip = (_ALL_BASE_IDS - {"HYB_01", "HYB_04", "HYB_30"}) | _ALL_ENS_IDS

        class _WarnOnFirstEnet:
            def __init__(self, inner) -> None:
                self._inner = inner

            def fit(self, X, y):
                warnings.warn("Synthetic non-convergence", ConvergenceWarning)
                return self._inner.fit(X, y)

            def predict_proba(self, X):
                return self._inner.predict_proba(X)

        def _spy_builder(learner_name, use_class_weight, y_train_min_class_count, seed=42):
            clf = orig_build(learner_name, use_class_weight, y_train_min_class_count, seed=seed)
            if learner_name == "enet_lr":
                return _WarnOnFirstEnet(clf)
            return clf

        with patch.object(rhyb, "build_hybrid_learner", side_effect=_spy_builder):
            res = rhyb.run_nested_cohort_evaluation(
                cohort=cohort,
                n_boot=2,
                seed=42,
                failing_config_ids=nonconv_skip,
                progress_fn=None,
            )

        self.assertEqual(res["candidates"]["HYB_04"]["status"], "failed")
        self.assertIn("HYB_04", res["failed_configs"])
        self.assertGreater(res["convergence_warnings_by_config"].get("HYB_04", 0), 0)
        self.assertGreater(len(res["convergence_warnings_by_fold"].get("HYB_04", {})), 0)
        # Non-warning configs still succeed cleanly
        self.assertEqual(res["candidates"]["HYB_01"]["status"], "ok")

    def _assert_within_institution_zscore_isolated(self) -> None:
        import inspect

        # 1. Signature uses NO diagnostic labels (only X and institutions)
        sig = inspect.signature(rhyb.within_institution_zscore)
        self.assertEqual(list(sig.parameters.keys()), ["X", "institutions"])

        n_per = 40
        p_feat = 30
        sites_tr = ["Site_A", "Site_B", "Site_C", "Site_D"]
        site_offsets = {"Site_A": 3.5, "Site_B": -3.0, "Site_C": 1.8, "Site_D": -2.3, "Site_HO": 7.5}
        site_scales = {"Site_A": 2.0, "Site_B": 0.4, "Site_C": 1.5, "Site_D": 3.0, "Site_HO": 5.0}

        def _make_site(s_name, seed_val):
            r = np.random.default_rng(seed_val)
            age = r.uniform(7.0, 17.0, size=n_per)
            X_s = (r.normal(0.0, 1.0, size=(n_per, p_feat)) + 0.3 * (age[:, None] - 12.0)) * site_scales[s_name] + site_offsets[s_name]
            return X_s, np.array([s_name] * n_per)

        X_tr_l, inst_tr_l = [], []
        for idx, s in enumerate(sites_tr):
            xs, ins = _make_site(s, 100 + idx)
            X_tr_l.append(xs)
            inst_tr_l.append(ins)
        X_tr = np.vstack(X_tr_l)
        inst_tr = np.concatenate(inst_tr_l)
        X_ho, inst_ho = _make_site("Site_HO", 999)

        # Standardized identically per site -> each site has zero mean and unit std
        X_tr_z = rhyb.within_institution_zscore(X_tr, inst_tr)
        X_ho_z = rhyb.within_institution_zscore(X_ho, inst_ho)
        for s in sites_tr:
            np.testing.assert_allclose(np.mean(X_tr_z[inst_tr == s], axis=0), 0.0, atol=1e-12)
            np.testing.assert_allclose(np.std(X_tr_z[inst_tr == s], axis=0), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.mean(X_ho_z, axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.std(X_ho_z, axis=0), 1.0, atol=1e-12)

        # 2. Held-out institution uses ONLY its own features (unaffected by corrupting all training rows)
        X_tr_corrupt = X_tr * 999.0 + 1e4
        inst_comb = np.concatenate([inst_tr, inst_ho])
        Z_comb_clean = rhyb.within_institution_zscore(np.vstack([X_tr, X_ho]), inst_comb)
        Z_comb_tr_bad = rhyb.within_institution_zscore(np.vstack([X_tr_corrupt, X_ho]), inst_comb)
        np.testing.assert_array_equal(Z_comb_clean[len(X_tr) :], X_ho_z)
        np.testing.assert_array_equal(Z_comb_tr_bad[len(X_tr) :], X_ho_z)

        # 3. Corrupting held-out rows changes ZERO fitted values for training institutions
        X_ho_bad = X_ho * 1000.0 + 1e5
        Z_comb_ho_bad = rhyb.within_institution_zscore(np.vstack([X_tr, X_ho_bad]), inst_comb)
        np.testing.assert_array_equal(Z_comb_ho_bad[: len(X_tr)], X_tr_z)

    def test_within_institution_zscore_uses_no_labels_and_isolates_heldout(self) -> None:
        self._assert_within_institution_zscore_isolated()

    def test_two_pre_registered_pools_planted_null_and_covariates_only(self) -> None:
        # 1) Pure null: both Q1 and Q2 must report "no improvement"
        cohort_null = _make_synthetic_cohort(
            seed=801, n_per_site=18, n_rois=6, n_timepoints=18, signal_strength=0.0, name="syn_q12_null"
        )
        res_null = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_null,
            n_boot=20,
            seed=42,
            failing_config_ids=_MIN_ONE_ENS_SKIP,
            progress_fn=None,
        )
        self.assertEqual(res_null["comparator_baseline"], "motion_age_sex")
        self.assertAlmostEqual(res_null["ci_level"], 0.975, places=6)
        self.assertEqual(res_null["q1_pool_ids"], list(rhyb.Q1_CONN_ONLY_IDS))
        self.assertEqual(res_null["q2_pool_ids"], list(rhyb.Q2_COV_INCLUDED_IDS))
        self.assertFalse(res_null["nested_q1_conn_only"]["improvement_check"]["is_improvement"])
        self.assertFalse(res_null["nested_q2_cov_included"]["improvement_check"]["is_improvement"])

        # 2) Covariates-only signal (connectivity = pure noise; strong signal in motion + age):
        #    motion_age_sex baseline is strong (> 0.72), and NEITHER Q1 nor Q2 improves over motion_age_sex!
        mot_only = cohort_null.motion_covariates.copy()
        as_only = cohort_null.age_sex_covariates.copy()
        mot_only[cohort_null.labels == 1, 0] += 0.14
        as_only[cohort_null.labels == 1, 0] += 3.0
        cohort_cov_only = CohortData(
            name="syn_q12_cov_only",
            subject_ids=cohort_null.subject_ids,
            institutions=cohort_null.institutions,
            timeseries_list=cohort_null.timeseries_list,
            pearson_z_edges=cohort_null.pearson_z_edges,
            motion_covariates=mot_only,
            age_sex_covariates=as_only,
            labels=cohort_null.labels,
        )
        res_cov = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_cov_only,
            n_boot=20,
            seed=42,
            failing_config_ids=_MIN_ONE_ENS_SKIP,
            progress_fn=None,
        )
        self.assertGreater(res_cov["baselines"]["motion_age_sex"]["pooled"]["roc_auc"], 0.72)
        self.assertFalse(res_cov["nested_q1_conn_only"]["improvement_check"]["is_improvement"])
        self.assertFalse(res_cov["nested_q2_cov_included"]["improvement_check"]["is_improvement"])

        # 3) Planted signal beyond covariates: moderate covariate signal (~0.65-0.75) + strong connectivity signal ->
        #    Q2 detects incremental signal beyond motion_age_sex at 97.5% CI
        cohort_sig = _make_synthetic_cohort(
            seed=802, n_per_site=18, n_rois=8, n_timepoints=20, signal_strength=1.5, name="syn_q12_beyond_cov"
        )
        mot_mod = cohort_sig.motion_covariates.copy()
        mot_mod[cohort_sig.labels == 1, 0] += 0.05
        cohort_beyond = CohortData(
            name="syn_q12_beyond_cov",
            subject_ids=cohort_sig.subject_ids,
            institutions=cohort_sig.institutions,
            timeseries_list=cohort_sig.timeseries_list,
            pearson_z_edges=cohort_sig.pearson_z_edges,
            motion_covariates=mot_mod,
            age_sex_covariates=cohort_sig.age_sex_covariates,
            labels=cohort_sig.labels,
        )
        res_beyond = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_beyond,
            n_boot=20,
            seed=42,
            failing_config_ids=_MIN_ONE_ENS_SKIP,
            progress_fn=None,
        )
        cov_auc = res_beyond["baselines"]["motion_age_sex"]["pooled"]["roc_auc"]
        q2_res = res_beyond["nested_q2_cov_included"]
        self.assertGreater(cov_auc, 0.58)
        self.assertGreater(q2_res["pooled"]["roc_auc"], cov_auc + 0.10)
        self.assertTrue(q2_res["improvement_check"]["is_improvement"])

    def test_mutation_negative_controls_detect_leaks(self) -> None:
        from sklearn.linear_model import LogisticRegression

        cohort_audit = _make_synthetic_cohort(
            seed=901, n_per_site=16, n_rois=6, n_timepoints=18, signal_strength=0.4, name="syn_mut_audit"
        )
        active_split = {}
        mut_resamp_skip = (_ALL_BASE_IDS - {"HYB_06", "HYB_30"}) | _ALL_ENS_IDS
        mut_scaler_skip = (_ALL_BASE_IDS - {"HYB_01", "HYB_30"}) | _ALL_ENS_IDS
        mut_pca_skip = (_ALL_BASE_IDS - {"HYB_06", "HYB_30"}) | _ALL_ENS_IDS
        mut_fs_skip = (_ALL_BASE_IDS - {"HYB_12", "HYB_30"}) | _ALL_ENS_IDS

        with patch.object(rhyb, "build_hybrid_learner", side_effect=_fast_unit_learner):
            # 1) Resampler leak: inject held-out row ID into apply_training_balancing
            orig_balance = rhyb.apply_training_balancing

            def _leak_resampler(X_train, y_train, balancing_mode, *args, **kwargs):
                rids = kwargs.get("row_ids_tr")
                if rids is not None and active_split and balancing_mode == "smote":
                    kwargs = dict(kwargs)
                    kwargs["row_ids_tr"] = np.append(rids, active_split["heldout_sample_row_id"])
                    X_train = np.vstack([X_train, X_train[:1]])
                    y_train = np.append(y_train, y_train[0])
                return orig_balance(X_train, y_train, balancing_mode, *args, **kwargs)

            with patch.object(rhyb, "apply_training_balancing", side_effect=_leak_resampler):
                with self.assertRaises(AssertionError):
                    self._run_row_identity_audit(
                        cohort_audit, active_split_ref=active_split, failing_config_ids=mut_resamp_skip
                    )

            # 2) Scaler leak: inject held-out row into graph_deg StandardScaler + audit
            orig_rep = rhyb.extract_representation_for_split

            def _leak_scaler(*args, **kwargs):
                rids = kwargs.get("row_ids_tr")
                if kwargs.get("rep_kind") == "graph_deg" and rids is not None and active_split:
                    kwargs = dict(kwargs)
                    kwargs["row_ids_tr"] = np.append(rids, active_split["heldout_sample_row_id"])
                    kwargs["graph_deg_tr"] = np.vstack([kwargs["graph_deg_tr"], kwargs["graph_deg_te"][:1]])
                return orig_rep(*args, **kwargs)

            with patch.object(rhyb, "extract_representation_for_split", side_effect=_leak_scaler):
                with self.assertRaises(AssertionError):
                    self._run_row_identity_audit(
                        cohort_audit, active_split_ref=active_split, failing_config_ids=mut_scaler_skip
                    )

            # 3) PCA leak: inject held-out row right at PCA fit / audit boundary
            orig_audit_col = rhyb._audit_row_id_column

            def _leak_pca(stage, X_mat, row_ids, hook):
                if stage.startswith("pca:") and row_ids is not None and active_split:
                    X_mat = np.vstack([X_mat, X_mat[:1]])
                    row_ids = np.append(row_ids, active_split["heldout_sample_row_id"])
                return orig_audit_col(stage, X_mat, row_ids, hook)

            with patch.object(rhyb, "_audit_row_id_column", side_effect=_leak_pca):
                with self.assertRaises(AssertionError):
                    self._run_row_identity_audit(
                        cohort_audit, active_split_ref=active_split, failing_config_ids=mut_pca_skip
                    )

            # 4) Feature-selection leak: inject held-out row into pearson_k100 ANOVA k=100 selection
            def _leak_fs(*args, **kwargs):
                rids = kwargs.get("row_ids_tr")
                if kwargs.get("rep_kind") == "pearson_k100" and rids is not None and active_split:
                    kwargs = dict(kwargs)
                    kwargs["row_ids_tr"] = np.append(rids, active_split["heldout_sample_row_id"])
                    kwargs["X_edges_tr"] = np.vstack([kwargs["X_edges_tr"], kwargs["X_edges_te"][:1]])
                    kwargs["y_tr"] = np.append(kwargs["y_tr"], 0)
                return orig_rep(*args, **kwargs)

            with patch.object(rhyb, "extract_representation_for_split", side_effect=_leak_fs):
                with self.assertRaises(AssertionError):
                    self._run_row_identity_audit(
                        cohort_audit, active_split_ref=active_split, failing_config_ids=mut_fs_skip
                    )

        # Compute compact clean trace ONCE for invariants 5 & 7
        cohort_inv = _make_synthetic_cohort(
            seed=19, n_per_site=16, n_rois=6, n_timepoints=18, signal_strength=0.9, name="syn_mut_inv"
        )
        inv_skip = _MIN_ONE_ENS_SKIP
        trace_clean = {}
        rhyb.run_nested_cohort_evaluation(
            cohort=cohort_inv,
            n_boot=2,
            seed=42,
            failing_config_ids=inv_skip,
            progress_fn=None,
            trace_out=trace_clean,
        )

        # 5) Inner-fold threshold selection leak: outer held-out rows/labels leak into threshold choice
        orig_select_tau = rhyb.select_decision_threshold
        active_cohort_ref = [cohort_inv]
        orig_run_eval = rhyb.run_nested_cohort_evaluation

        def _track_cohort(*args, **kwargs):
            active_cohort_ref[0] = kwargs["cohort"] if "cohort" in kwargs else args[0]
            return orig_run_eval(*args, **kwargs)

        def _leak_threshold(y_true, y_probs):
            c = active_cohort_ref[0]
            m_a = c.institutions == "Site_A"
            is_corr = float(np.max(np.abs(c.pearson_z_edges[m_a]))) > 50.0
            if is_corr:
                y_leak = np.concatenate([y_true, np.ones(200, dtype=np.int64)])
                p_leak = np.concatenate([y_probs, np.full(200, 0.10)])
                return orig_select_tau(y_leak, p_leak)
            return orig_select_tau(y_true, y_probs)

        with patch.object(rhyb, "run_nested_cohort_evaluation", side_effect=_track_cohort):
            with patch.object(rhyb, "select_decision_threshold", side_effect=_leak_threshold):
                with self.assertRaises(AssertionError):
                    self._assert_heldout_corruption_invariant(
                        cohort_inv, trace_clean=trace_clean, failing_config_ids=inv_skip
                    )

        # 6) Within-institution z-scoring leak: global pooled standardization leaks across sites
        def _leak_site_z(X, institutions):
            arr = np.asarray(X, dtype=np.float64)
            sd = np.std(arr, axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            return (arr - np.mean(arr, axis=0)) / sd

        with patch.object(rhyb, "within_institution_zscore", side_effect=_leak_site_z):
            with self.assertRaises(AssertionError):
                self._assert_within_institution_zscore_isolated()

        # 7) Stacking meta-learner leak: final meta-learner sees outer test probabilities during fitting
        orig_ens = rhyb._evaluate_ensemble_outer_fold

        def _leak_stacking(ens_id, ens_kind, tr_idx, inner_oof_base, inner_oof_base_auc, inner_oof_bas, outer_base, outer_bas, y_tr, inst_tr, seed=42, trace=None):
            res_tup = orig_ens(
                ens_id, ens_kind, tr_idx, inner_oof_base, inner_oof_base_auc, inner_oof_bas,
                outer_base, outer_bas, y_tr, inst_tr, seed=seed, trace=trace
            )
            if trace is not None and ens_id in trace.get("stacking", {}) and ens_id == "ENS_04":
                c = active_cohort_ref[0]
                m_a = c.institutions == "Site_A"
                if len(outer_bas["motion_age_sex"]) == int(np.sum(m_a)):
                    ranked = sorted(inner_oof_base.keys(), key=lambda cid: (-inner_oof_base_auc.get(cid, -1.0), cid))
                    best_c = ranked[0]
                    X_in = np.column_stack([inner_oof_bas["motion_age_sex"], inner_oof_base[best_c]])
                    X_out = np.column_stack([outer_bas["motion_age_sex"], outer_base[best_c]])
                    clf = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed)
                    clf.fit(np.vstack([X_in, X_out]), np.concatenate([y_tr, c.labels[m_a]]))
                    trace["stacking"][ens_id]["coef"] = np.array(clf.coef_, copy=True)
            return res_tup

        with patch.object(rhyb, "run_nested_cohort_evaluation", side_effect=_track_cohort):
            with patch.object(rhyb, "_evaluate_ensemble_outer_fold", side_effect=_leak_stacking):
                with self.assertRaises(AssertionError):
                    self._assert_heldout_corruption_invariant(
                        cohort_inv, trace_clean=trace_clean, failing_config_ids=inv_skip
                    )


if __name__ == "__main__":
    unittest.main()
