import tempfile
import unittest
from pathlib import Path

from scripts.monitor_cfr_plus_30_sparse_selector import payload, plot


class SparseDashboardTests(unittest.TestCase):
    def test_empty_run_serves_data_and_plot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data = payload(Path(directory))
            self.assertEqual(set(data["arms"]), {"sparse_uniform", "sparse_guided"})
            self.assertEqual(data["evaluations"], [])
            self.assertTrue(plot(data).startswith(bytes.fromhex("89504e47")))

    def test_fork_fit_without_minute_still_plots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            arm = Path(directory) / "sparse_uniform"
            arm.mkdir()
            (arm / "q_fit.jsonl").write_text(
                '{"at_fork": true, "validation_mse": 0.2}\n', encoding="utf-8",
            )
            self.assertTrue(plot(payload(Path(directory))).startswith(bytes.fromhex("89504e47")))


if __name__ == "__main__":
    unittest.main()
