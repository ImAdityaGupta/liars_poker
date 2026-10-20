import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.monitor_cfr_plus_69_sparse_adaptive import payload, read_training


class Sparse69DashboardTests(unittest.TestCase):
    def test_reads_latest_complete_training_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.jsonl"
            path.write_text(
                json.dumps({"iteration": 1, "measured_training_min": 0.1}) + "\n"
                + json.dumps({"iteration": 2, "measured_training_min": 0.2}) + "\n"
                + '{"iteration":', encoding="utf-8",
            )
            sampled, latest = read_training(path)
            self.assertEqual(latest["iteration"], 2)
            self.assertEqual(len(sampled), 2)

    def test_payload_reports_snapshot_and_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "training.jsonl").write_text(
                json.dumps({"iteration": 3, "q_ready": True}) + "\n", encoding="utf-8"
            )
            (run / "snapshots.jsonl").write_text(
                json.dumps({"snapshot": "0030m", "iteration": 3,
                            "measured_training_min": 30.0}) + "\n", encoding="utf-8"
            )
            (run / "snapshots" / "0030m").mkdir(parents=True)
            (run / "snapshots" / "0030m" / "READY.json").write_text("{}", encoding="utf-8")
            (run / "latest_checkpoint.pt").write_bytes(b"checkpoint")
            with patch("scripts.monitor_cfr_plus_69_sparse_adaptive.gpu_status", return_value={}):
                data = payload(run)
            self.assertEqual(data["latest"]["iteration"], 3)
            self.assertTrue(data["snapshot_status"][0]["ready"])
            self.assertGreater(data["checkpoint_gib"], 0)

    def test_payload_identifies_ongoing_refit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "training.jsonl").write_text(
                json.dumps({"iteration": 7, "measured_training_min": 30.0}) + "\n",
                encoding="utf-8",
            )
            snapshot = run / "snapshots" / "0030m"
            snapshot.mkdir(parents=True)
            (snapshot / "FIT_INPUT.pt").write_bytes(b"frozen")
            with patch("scripts.monitor_cfr_plus_69_sparse_adaptive.gpu_status", return_value={}):
                data = payload(run)
            self.assertEqual(data["fitting_snapshot"], "0030m")
            self.assertTrue(data["snapshot_status"][0]["fitting"])


if __name__ == "__main__":
    unittest.main()
