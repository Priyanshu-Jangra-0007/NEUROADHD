"""Tests for benchmark_service run selection and job-state handling."""
import json
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from services import benchmark_service as svc


class TestLatestRun(unittest.TestCase):
    def test_latest_run_skips_runs_without_reports_and_ignores_index_order(self, ):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            for name in ("run_old", "run_new", "metrics_only"):
                (runs / name).mkdir()
            (runs / "run_old" / "run_report.json").write_text("{}")
            (runs / "run_new" / "run_report.json").write_text("{}")
            index = [  # deliberately unsorted; the newest entry has no report
                {"run_id": "metrics_only", "created_at": "2026-10-21T00:00:00"},
                {"run_id": "run_old", "created_at": "2026-10-01T00:00:00"},
                {"run_id": "run_new", "created_at": "2026-10-04T00:00:00"},
            ]
            (runs / "index.json").write_text(json.dumps(index))
            with mock.patch.object(svc, "RUNS_DIR", runs), mock.patch.object(svc, "INDEX_FILE", runs / "index.json"):
                self.assertEqual(svc.get_latest_run_id(), "run_new")

    def test_load_run_report_rejects_traversal(self):
        for bad in ("..", ".", "a/b", ""):
            with self.assertRaises(FileNotFoundError):
                svc.load_run_report(bad)


class TestJobState(unittest.TestCase):
    def setUp(self):
        svc.CURRENT_JOB.clear()
        svc.CURRENT_JOB.update(dict(svc._IDLE_JOB, log_output=[]))

    def test_job_state_is_visible_through_imported_reference_and_single_slot(self):
        ref = svc.CURRENT_JOB  # what server.py holds
        cmd = [sys.executable, "-c", "import time; print('hi'); time.sleep(1.0)"]
        self.assertTrue(svc._start_job(cmd, "single_model", "x"))
        self.assertEqual(ref["status"], "running")
        self.assertFalse(svc._start_job(cmd, "single_model", "y"), "second job must be refused")
        for _ in range(50):
            if ref["status"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(ref["status"], "completed")
        self.assertIn("hi", ref["log_output"])

    def test_missing_executable_marks_job_failed(self):
        self.assertTrue(svc._start_job(["/nonexistent/python"], "single_model", "x"))
        for _ in range(50):
            if svc.CURRENT_JOB["status"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(svc.CURRENT_JOB["status"], "failed")


if __name__ == "__main__":
    unittest.main()
