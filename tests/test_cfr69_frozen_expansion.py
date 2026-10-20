import json
from pathlib import Path
import tempfile
import unittest

from scripts.probe_cfr69_frozen_expansion import SCHEDULES, buffer_audit


class FrozenExpansionTests(unittest.TestCase):
    def test_schedules_are_absolute_own_decision_budgets(self):
        self.assertEqual(SCHEDULES["E20"], (69, 20, 10, 2))
        self.assertEqual(SCHEDULES["E43"], (69, 4, 3))

    def test_buffer_audit_distinguishes_capacity_from_fit_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            for arm in ("L1", "L3", "L10", "E42", "E82", "E43", "E20"):
                run = parent / ("cfr69_lr_screen_20261013" if arm.startswith("L")
                                else "cfr69_edge_allocation_20261014") / arm
                run.mkdir(parents=True)
                (run / "manifest.json").write_text(json.dumps({"settings": {
                    "regret_buffer_capacity": 8_000_000, "regret_train_steps": 24,
                    "regret_batch_size": 4096}}))
                row = {"iteration": 101, "regret_buffer_sizes": [100000, 200000],
                       "regret_records": [100000, 200000],
                       "regret_fit_metrics": [{"visited_infosets": 50000}, {"visited_infosets": 100000}]}
                (run / "training.jsonl").write_text(json.dumps(row) + "\n")
            result = buffer_audit(parent)["E20"]
            self.assertEqual(result["record_size_mismatches"], 0)
            self.assertEqual(result["maximum_buffer_rows"], [100000, 200000])
            self.assertEqual(result["latest_100"][0]["row_draws_per_update"], 98304)
            self.assertGreater(result["latest_100"][0]["expected_row_fraction_drawn"],
                               result["latest_100"][1]["expected_row_fraction_drawn"])


if __name__ == "__main__":
    unittest.main()
