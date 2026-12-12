"""Automated tests for single-subject fMRI inference pipeline."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predict_subject import predict_single_subject


def write_synthetic_scan(path: Path, timepoints: int = 120, seed: int = 0) -> Path:
    """Write a valid CC200 ROI file (200 ROI rows x T timepoints) so tests do not need raw data."""
    values = np.random.RandomState(seed).normal(size=(200, timepoints))
    df = pd.DataFrame(values)
    df.insert(0, "ROI", np.arange(1, 201))
    df.to_csv(path, index=False)
    return path


class TestSingleSubjectInference(unittest.TestCase):
    def setUp(self):
        # The real ADHD-200 subject is gitignored; fall back to a synthetic scan on a clean clone.
        real = PROJECT_ROOT / "data/adhd200/raw/cc200/1017176_session_1/roi_CC200.csv"
        if real.is_file():
            self.sample_subject = real
        else:
            self._tmp = tempfile.TemporaryDirectory()
            self.addCleanup(self._tmp.cleanup)
            self.sample_subject = write_synthetic_scan(Path(self._tmp.name) / "roi_CC200.csv")

    def test_inference_on_existing_subject(self):
        """Test complete inference pipeline on a subject file."""
        self.assertTrue(self.sample_subject.is_file(), f"Sample subject missing: {self.sample_subject}")

        result = predict_single_subject(self.sample_subject)

        # Structure checks
        self.assertIn("input_validation", result)
        self.assertIn("prediction", result)
        self.assertIn("disclaimer", result)

        # Validation checks
        val = result["input_validation"]
        self.assertEqual(val["status"], "VALIDATED (PASS)")
        self.assertEqual(val["roi_count"], 200)
        self.assertEqual(val["features_extracted"], 19_900)
        self.assertEqual(val["features_selected"], 100)
        self.assertGreaterEqual(val["timepoints"], 50)

        # Prediction probability checks
        pred = result["prediction"]
        self.assertIn(pred["predicted_class"], [0, 1])
        self.assertTrue(0.0 <= pred["adhd_probability"] <= 1.0)
        self.assertTrue(0.0 <= pred["control_probability"] <= 1.0)
        self.assertAlmostEqual(
            pred["adhd_probability"] + pred["control_probability"], 1.0, places=4
        )
        self.assertIn(pred["class_label"], ["ADHD Pattern", "Typical Control Pattern"])

    def test_inference_rejects_nonexistent_file(self):
        """Test that missing file paths raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            predict_single_subject("/non/existent/path/to/roi_CC200.csv")

    def test_inference_rejects_invalid_roi_count(self):
        """Test that inputs with incorrect ROI row count (e.g. 50 instead of 200) are rejected."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_csv = Path(tmp_dir) / "roi_CC200_bad.csv"
            # Create a 50 ROI x 100 timepoints dummy table
            dummy = np.random.normal(size=(50, 100))
            df = pd.DataFrame(dummy)
            df.insert(0, "ROI", np.arange(1, 51))
            df.to_csv(bad_csv, index=False)

            with self.assertRaises(ValueError) as ctx:
                predict_single_subject(bad_csv)
            self.assertIn("expected 200 ROI rows", str(ctx.exception))

    def test_inference_rejects_too_few_timepoints(self):
        """2-3 timepoints make every correlation +/-1; such scans must be rejected, not scored."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            for t in (3, 49):
                short = write_synthetic_scan(Path(tmp_dir) / f"short_{t}.csv", timepoints=t)
                with self.assertRaises(ValueError) as ctx:
                    predict_single_subject(short)
                self.assertIn("timepoints", str(ctx.exception))

    def test_inference_accepts_minimum_timepoints(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ok = write_synthetic_scan(Path(tmp_dir) / "ok.csv", timepoints=50)
            result = predict_single_subject(ok)
            self.assertEqual(result["input_validation"]["timepoints"], 50)


if __name__ == "__main__":
    unittest.main()
