import unittest

from scripts.run_cfr_plus_30_action_value_fork import iteration_root_counts


class SparseScheduleTests(unittest.TestCase):
    def test_roots_follow_iteration_not_elapsed_time(self) -> None:
        config = {"k_start": 1024, "k_end": 16384, "root_ramp_iterations": 20000}
        self.assertEqual(iteration_root_counts(0, config), (640, 2432))
        middle = iteration_root_counts(10000, config)
        self.assertGreater(middle[0], 640)
        self.assertGreater(middle[1], 2432)
        self.assertEqual(iteration_root_counts(20000, config),
                         iteration_root_counts(30000, config))


if __name__ == "__main__":
    unittest.main()
