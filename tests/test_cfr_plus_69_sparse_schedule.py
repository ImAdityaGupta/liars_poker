import unittest

from scripts.run_cfr_plus_69_sparse_adaptive import (
    default_q_fit_iterations, next_q_fit_iteration, q_fit_due,
    reconcile_q_fit_schedule, root_counts,
)


class Sparse69ScheduleTests(unittest.TestCase):
    def test_default_q_fit_cadence_matches_intended_edges(self) -> None:
        self.assertEqual(default_q_fit_iterations(200_000), 500)
        self.assertEqual(default_q_fit_iterations(1_000_000), 100)
        with self.assertRaises(ValueError):
            default_q_fit_iterations(0)

    def test_q_fit_migrates_from_time_to_iteration_cadence(self) -> None:
        progress = {"iteration": 5000, "measured_training_s": 100_000,
                    "next_q_fit_s": 100, "next_q_fit_iteration": None}
        config = {"q_fit_iterations": 500}
        reconcile_q_fit_schedule(progress, {"q_fit_minutes": 5}, config)
        self.assertEqual(progress["next_q_fit_iteration"], 5500)
        self.assertFalse(q_fit_due(progress, config))
        progress["iteration"] = 5499
        self.assertFalse(q_fit_due(progress, config))
        progress["iteration"] = 5500
        self.assertTrue(q_fit_due(progress, config))
        progress["next_q_fit_iteration"] = next_q_fit_iteration(5500, 500)
        reconcile_q_fit_schedule(progress, config, config)
        self.assertEqual(progress["next_q_fit_iteration"], 6000)

    def test_legacy_time_cadence_still_works(self) -> None:
        progress = {"iteration": 100, "measured_training_s": 299, "next_q_fit_s": 300}
        self.assertFalse(q_fit_due(progress, {"q_fit_minutes": 5}))
        progress["measured_training_s"] = 300
        self.assertTrue(q_fit_due(progress, {"q_fit_minutes": 5}))

    def test_roots_ramp_by_iteration(self) -> None:
        config = {"k_start": 1024, "k_end": 4096,
                  "ramp_iterations": 20000, "regret_buffer_capacity": 8_000_000}
        progress = {"regret_records_per_root": [0.0, 0.0]}
        self.assertEqual(root_counts(0, config, progress), (640, 2432))
        self.assertEqual(root_counts(20000, config, progress), (2432, 9856))
        self.assertEqual(root_counts(30000, config, progress), (2432, 9856))

    def test_record_cap_restricts_roots(self) -> None:
        config = {"k_start": 1024, "k_end": 4096,
                  "ramp_iterations": 20000, "regret_buffer_capacity": 8_000_000}
        progress = {"regret_records_per_root": [5000.0, 1000.0]}
        counts = root_counts(20000, config, progress)
        self.assertLess(counts[0], 2432)
        self.assertLess(counts[1], 9856)
        self.assertLessEqual(counts[0] * 5000, 0.8 * 8_000_000)
        self.assertLessEqual(counts[1] * 1000, 0.8 * 8_000_000)

    def test_smoke_roots_are_small(self) -> None:
        config = {"k_start": 8, "k_end": 8,
                  "ramp_iterations": 20000, "regret_buffer_capacity": 8192}
        self.assertEqual(root_counts(0, config, {"regret_records_per_root": [0.0, 0.0]}),
                         (5, 19))


if __name__ == "__main__":
    unittest.main()
