import json
import unittest

from scripts.cfr_plus_69_edge_budget import allocated_roots, observe, target_edges
from scripts.queue_cfr_plus_69_edge_allocation import ARMS, block_plan, child_command


class EdgeBudgetTests(unittest.TestCase):
    def test_runtime_target_changes_without_resetting_roots_or_observations(self):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edge_target.json"
            self.assertEqual(target_edges(self.config, path), 10_000_000)
            path.write_text(json.dumps({"edge_target": 6_000_000}))
            target = target_edges(self.config, path)
            allocated_roots(self.config, self.progress)
            for _ in range(10):
                observe(self.config, self.progress, 6_000_000, target)
            state = self.progress["edge_controller"]
            self.assertEqual(state["nominal_k"], 8192)
            self.assertEqual(state["observations"], 10)
            self.assertEqual(state["target_edges"], 6_000_000)
            path.write_text(json.dumps({"edge_target": -1}))
            with self.assertRaises(ValueError):
                target_edges(self.config, path)

    def setUp(self):
        self.config = {"k_start": 8192, "edge_max_k": 32768, "edge_target": 10_000_000,
                       "regret_buffer_capacity": 8_000_000, "edge_record_fraction": 0.8}
        self.progress = {"regret_records_per_root": [0, 0]}

    def test_first_update_at_ten_then_every_fifty(self):
        self.assertEqual(allocated_roots(self.config, self.progress), (4928, 19648))
        for _ in range(9):
            observe(self.config, self.progress, 5_000_000)
        self.assertEqual(self.progress["edge_controller"]["nominal_k"], 8192)
        observe(self.config, self.progress, 5_000_000)
        self.assertEqual(self.progress["edge_controller"]["nominal_k"], 9856)
        for _ in range(49):
            observe(self.config, self.progress, 20_000_000)
        self.assertEqual(self.progress["edge_controller"]["updates"], 1)
        observe(self.config, self.progress, 20_000_000)
        self.assertEqual(self.progress["edge_controller"]["nominal_k"], 7872)

    def test_partial_window_survives_serialization(self):
        allocated_roots(self.config, self.progress)
        for _ in range(5):
            observe(self.config, self.progress, 8_000_000)
        resumed = json.loads(json.dumps(self.progress))
        for _ in range(5):
            observe(self.config, resumed, 8_000_000)
        self.assertEqual(resumed["edge_controller"]["updates"], 1)

    def test_record_guard_and_max_k_are_reported(self):
        self.progress["regret_records_per_root"] = [2000, 1000]
        roots = allocated_roots(self.config, self.progress)
        self.assertEqual(roots, (3200, 6400))
        self.assertEqual(self.progress["edge_controller"]["limits"], ["regret_rows_p1", "regret_rows_p2"])
        self.progress["edge_controller"]["nominal_k"] = 50000
        allocated_roots(self.config, self.progress)
        self.assertIn("max_k", self.progress["edge_controller"]["limits"])

    def test_four_arms_eight_rounds_and_no_prefix_fork(self):
        plan = list(block_plan())
        self.assertEqual(len(plan), 32)
        self.assertEqual(plan[:4], [(arm, 15) for arm in ARMS])
        self.assertEqual(plan[-4:], [(arm, 120) for arm in ARMS])
        from pathlib import Path
        command = child_command(Path("/runs"), "E20", 120)
        self.assertNotIn("--fork-from", command)
        self.assertIn("10000000", command)
        self.assertEqual(command[-1], "120")

    def test_dashboard_merges_rotation_progress(self):
        import tempfile
        from pathlib import Path
        from scripts.monitor_cfr_plus_69_lr_screen import payload
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "edge_status_bundle.json").write_text(json.dumps({
                "rotation": {"status": "running", "active_arm": "E42", "target_min_per_arm": 120},
                "training": {"E42": {"iteration": 30, "edge_controller": {"nominal_k": 9000}}},
            }))
            result = payload(root)
            self.assertEqual(result["edge_allocation"]["target_min_per_arm"], 120)
            self.assertEqual(result["training"]["E42"]["edge_controller"]["nominal_k"], 9000)


if __name__ == "__main__":
    unittest.main()
