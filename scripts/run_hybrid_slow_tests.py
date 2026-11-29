"""Opt-in slow rehearsal-scale and multi-seed tests for scripts/run_hybrid_exploration.py.

These full-budget (32 base + 6 hybrid ensemble) multi-seed tests are kept out of
`tests/` so `python -m unittest discover -s tests` completes in under 3 minutes.
Run manually on demand:
    ./NeuroADHD/.venv/bin/python scripts/run_hybrid_slow_tests.py
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_hybrid_exploration as rhyb  # noqa: E402
from tests.test_run_hybrid_exploration import (  # noqa: E402
    TestRunHybridExploration,
    _make_synthetic_cohort,
)


class HybridSlowRehearsalTests(unittest.TestCase):
    def test_pure_null_nested_selection_removes_optimism_multiple_seeds(self) -> None:
        q1_aucs = []
        q2_aucs = []
        non_nested_best_aucs = []
        for s in range(2001, 2011):
            cohort = _make_synthetic_cohort(
                seed=s,
                n_per_site=60,
                n_rois=10,
                n_timepoints=25,
                signal_strength=0.0,
                name=f"syn_null_{s}",
            )
            res = rhyb.run_nested_cohort_evaluation(
                cohort=cohort, n_boot=10, seed=42, progress_fn=None
            )
            auc_q1 = float(res["nested_q1_conn_only"]["pooled"]["roc_auc"])
            auc_q2 = float(res["nested_q2_cov_included"]["pooled"]["roc_auc"])
            best_non_nested = max(
                float(cinfo["pooled"]["roc_auc"])
                for cinfo in res["candidates"].values()
                if cinfo.get("status") == "ok"
            )
            self.assertLessEqual(auc_q1, 0.58, f"Seed {s} Q1 nested AUC {auc_q1:.4f} > 0.58")
            self.assertLessEqual(auc_q2, 0.58, f"Seed {s} Q2 nested AUC {auc_q2:.4f} > 0.58")
            q1_aucs.append(auc_q1)
            q2_aucs.append(auc_q2)
            non_nested_best_aucs.append(best_non_nested)

        q1_mean = float(np.mean(q1_aucs))
        q2_mean = float(np.mean(q2_aucs))
        non_nested_mean = float(np.mean(non_nested_best_aucs))
        bias_gap = non_nested_mean - q1_mean
        print(
            f"[10-seed pure null] nested_q1_mean={q1_mean:.4f} "
            f"(max={max(q1_aucs):.4f}), nested_q2_mean={q2_mean:.4f}, "
            f"non_nested_best_mean={non_nested_mean:.4f}, selection_bias_gap={bias_gap:+.4f}"
        )
        self.assertLessEqual(q1_mean, 0.53)
        self.assertLessEqual(q2_mean, 0.53)
        self.assertGreaterEqual(bias_gap, 0.03)

    def test_full_38_config_planted_corrupt_and_row_audit(self) -> None:
        helper = TestRunHybridExploration()
        cohort_sig = _make_synthetic_cohort(
            seed=7, n_per_site=36, n_rois=15, n_timepoints=45, signal_strength=1.4, name="syn_full38"
        )
        res = rhyb.run_nested_cohort_evaluation(
            cohort=cohort_sig, n_boot=30, seed=42, progress_fn=None
        )
        self.assertEqual(res["failed_configs"], [])
        self.assertTrue(res["nested_q1_conn_only"]["improvement_check"]["is_improvement"])
        self.assertTrue(res["nested_q2_cov_included"]["improvement_check"]["is_improvement"])

        helper._assert_heldout_corruption_invariant(
            _make_synthetic_cohort(seed=19, n_per_site=36, signal_strength=0.9, name="syn_leak_full38")
        )
        res_aud, seen_records = helper._run_row_identity_audit(
            _make_synthetic_cohort(seed=11, n_per_site=30, signal_strength=0.4, name="syn_aud_full38")
        )
        self.assertEqual(res_aud["failed_configs"], [])
        self.assertGreater(len(seen_records), 0)

    def test_full_38_config_e2e_stdout_write_once(self) -> None:
        c564 = _make_synthetic_cohort(seed=51, n_per_site=26, signal_strength=0.6, name="primary_564")
        c620 = _make_synthetic_cohort(seed=52, n_per_site=28, signal_strength=0.6, name="all_620")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "out.json"
            ckpt_json = Path(tmpdir) / "ckpt.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                res = rhyb.run_hybrid_synthetic_e2e(
                    cohorts={"primary_564": c564, "all_620": c620},
                    output_path=out_json,
                    checkpoint_path=ckpt_json,
                    n_boot=20,
                    seed=42,
                    progress_fn=print,
                )
            lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 10)
            ckpt = json.loads(ckpt_json.read_text(encoding="utf-8"))
            self.assertEqual(ckpt["completed_cohorts"], ["primary_564", "all_620"])
            self.assertIn("primary_564", res)
            self.assertIn("all_620", res["sensitivity_analyses"])


if __name__ == "__main__":
    import time as _time

    class _TimedTextTestResult(unittest.TextTestResult):
        def startTest(self, test: unittest.TestCase) -> None:
            self._t0 = _time.perf_counter()
            super().startTest(test)

        def addSuccess(self, test: unittest.TestCase) -> None:
            dt = _time.perf_counter() - self._t0
            super().addSuccess(test)
            self.stream.writeln(f"[timing] {test.id()}: PASS ({dt:.2f}s)")

        def addFailure(self, test: unittest.TestCase, err) -> None:
            dt = _time.perf_counter() - self._t0
            super().addFailure(test, err)
            self.stream.writeln(f"[timing] {test.id()}: FAIL ({dt:.2f}s)")

        def addError(self, test: unittest.TestCase, err) -> None:
            dt = _time.perf_counter() - self._t0
            super().addError(test, err)
            self.stream.writeln(f"[timing] {test.id()}: ERROR ({dt:.2f}s)")

    unittest.main(
        verbosity=2,
        testRunner=unittest.TextTestRunner(verbosity=2, resultclass=_TimedTextTestResult),
    )
