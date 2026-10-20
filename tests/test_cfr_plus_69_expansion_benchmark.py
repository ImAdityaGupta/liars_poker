import unittest

from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.benchmark_cfr_plus_69_expansion import SCHEDULES, effective_schedule, fixed_roots


class ExpansionBenchmarkTests(unittest.TestCase):
    def test_schedule_uses_absolute_own_decision_index(self):
        traverser = object.__new__(GPUDeepCFRPlusTraverser)
        for schedule in SCHEDULES.values():
            traverser.action_sample_schedule = schedule
            actual = [traverser._scheduled_action_sample_count(decision) for decision in range(1, 6)]
            self.assertEqual(actual, effective_schedule(schedule)[1:])

    def test_historical_schedule_skips_four(self):
        self.assertEqual(effective_schedule((4, 2)), ["full", 2, 2, 2, 2, 2])

    def test_wide_schedule(self):
        self.assertEqual(effective_schedule(SCHEDULES["wide_20_10_2"]),
                         ["full", 20, 10, 2, 2, 2])

    def test_fixed_root_counts(self):
        self.assertEqual(fixed_roots(4096), (2432, 9856))
        self.assertEqual(fixed_roots(8192), (4928, 19648))


if __name__ == "__main__":
    unittest.main()
