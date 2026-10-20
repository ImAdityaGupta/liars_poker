import unittest

from scripts.plot_training_natural_units import interpolate_work, iteration_units, joined69, window_units


class NaturalUnitsTests(unittest.TestCase):
    def test_iteration_metrics_use_actual_counts_and_logged_timing(self):
        row = iteration_units({"roots_by_player": [64, 256], "sampled_claim_edges": 32000,
                               "timing": {"traversal_s": .6, "regret_training_s": .2,
                                          "strategy_training_s": .1}})
        self.assertEqual(row["roots_total"], 320)
        self.assertEqual(row["edges_per_root"], 100)
        self.assertAlmostEqual(row["traversal_to_fitting"], 2)

    def test_differences_not_cumulative_means_define_later_windows(self):
        points = window_units([
            {"iteration": 10, "roots": 100, "edges": 1000},
            {"iteration": 20, "roots": 300, "edges": 5000},
        ])
        self.assertEqual(points[0]["window_edges_per_root"], 10)
        self.assertEqual(points[1]["window_edges_per_root"], 20)
        self.assertEqual(points[1]["window_edges_per_iteration"], 400)
        for row in points:
            self.assertAlmostEqual(row["window_edges_per_root"] * row["window_roots_per_iteration"],
                                   row["window_edges_per_iteration"])

    def test_work_interpolation_does_not_extrapolate(self):
        work = [{"iteration": 10, "roots": 100, "edges": 1000},
                {"iteration": 20, "roots": 300, "edges": 5000}]
        row, source = interpolate_work(work, 15)
        self.assertEqual(row, {"roots": 200, "edges": 3000})
        self.assertIn("interpolation", source)
        with self.assertRaises(ValueError):
            interpolate_work(work, 21)

    def test_nonmonotone_work_is_rejected(self):
        with self.assertRaises(ValueError):
            window_units([{"iteration": 10, "roots": 100, "edges": 1000},
                          {"iteration": 20, "roots": 90, "edges": 2000}])

    def test_evaluation_must_match_exact_snapshot_iteration(self):
        work = {"L1": [{"snapshot": "0010m", "iteration": 100,
                        "cumulative_roots": [20, 80], "cumulative_sampled_claim_edges": 1000}]}
        estimate = {"iteration": 101, "exploitability_estimate": .4, "low": .3, "high": .5}
        dashboard = {"matches": [{"arm": "L1", "snapshot": "0010m", "depth1_call": estimate}]}
        self.assertEqual(joined69(work, dashboard), {})
        estimate["iteration"] = 100
        self.assertEqual(joined69(work, dashboard)["L1"][0]["window_edges_per_root"], 10)


if __name__ == "__main__":
    unittest.main()
