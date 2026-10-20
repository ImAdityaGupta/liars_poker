import unittest

from liars_poker.algo.traversal_batch_controller import TraversalBatchController
from liars_poker.algo.neural_cfr_plus_gpu import (
    action_value_limit_for_batch, action_value_record_budget,
)
from scripts.queue_cfr69_allocation_screen import oom_recovery_ceilings


def memory_sample(batch, base=20, peak=30):
    return {"roots": batch, "base_bytes": base, "peak_bytes": peak,
            "frontier_rows": batch * 10}


class TraversalBatchControllerTests(unittest.TestCase):
    def test_grows_every_five_iterations_by_at_most_one_and_half(self):
        controller = TraversalBatchController((32, 32), 100)
        for iteration in range(4):
            self.assertEqual(controller.observe((100, 100),
                [[memory_sample(32)], [memory_sample(32)]], [1, 1], [100, 100]), [])
        events = controller.observe((100, 100),
            [[memory_sample(32)], [memory_sample(32)]], [1, 1], [100, 100])
        self.assertEqual(controller.batches, [48, 48])
        self.assertEqual(len(events), 2)

    def test_uses_largest_recent_peak_not_mean(self):
        controller = TraversalBatchController((64, 64), 100)
        for iteration in range(5):
            peak = 90 if iteration == 0 else 30
            controller.observe((200, 200),
                [[memory_sample(64, peak=peak)], [memory_sample(64, peak=peak)]],
                [1, 1], [100, 100])
        self.assertEqual(controller.batches, [64, 64])

    def test_caps_at_roots_and_recovery_ceiling(self):
        controller = TraversalBatchController((64, 64), 100)
        controller.set_ceilings([80, 96])
        for iteration in range(15):
            controller.observe((79, 500),
                [[memory_sample(64)], [memory_sample(64)]], [1, 1], [100, 100])
        self.assertEqual(controller.batches, [64, 96])

    def test_small_cold_batch_can_grow(self):
        controller = TraversalBatchController((5, 5), 100)
        for iteration in range(5):
            controller.observe((200, 200),
                [[memory_sample(5)], [memory_sample(5)]], [1, 1], [100, 100])
        self.assertEqual(controller.batches, [7, 7])

    def test_tiny_starting_root_count_does_not_trap_desired_batch(self):
        controller = TraversalBatchController((128, 128), 100)
        self.assertEqual(controller.effective_batches((1, 4)), (1, 4))
        self.assertEqual(controller.batches, [128, 128])
        self.assertEqual(controller.effective_batches((128, 512)), (128, 128))

    def test_override_repairs_saved_one_root_batch_without_exceeding_ceiling(self):
        controller = TraversalBatchController((1, 512), 100)
        controller.previous_sizes = [1, None]
        controller.previous_rates = [0.1, None]
        controller.set_ceilings([64, 512])
        controller.raise_minimum(32)
        self.assertEqual(controller.batches, [32, 512])
        self.assertEqual(controller.previous_sizes[0], None)
        restored = TraversalBatchController.from_state_dict(controller.state_dict())
        self.assertEqual(restored.effective_batches((128, 512)), (32, 512))

    def test_reverts_slow_trial_and_restores_state(self):
        controller = TraversalBatchController((32, 32), 100)
        for iteration in range(5):
            controller.observe((200, 200),
                [[memory_sample(32)], [memory_sample(32)]], [1, 1], [100, 100])
        restored = TraversalBatchController.from_state_dict(controller.state_dict())
        for iteration in range(5):
            restored.observe((200, 200),
                [[memory_sample(48)], [memory_sample(48)]], [2, 2], [100, 100])
        self.assertEqual(restored.batches, [32, 32])
        self.assertEqual(restored.cooldown, [2, 2])

    def test_revert_does_not_persist_one_root_as_desired_batch(self):
        controller = TraversalBatchController((48, 48), 100)
        controller.previous_sizes = [32, None]
        controller.previous_rates = [0.005, None]
        for iteration in range(5):
            controller.observe((1, 200),
                [[memory_sample(1)], [memory_sample(48)]], [1, 1], [100, 100])
        self.assertEqual(controller.batches[0], 32)
        self.assertEqual(controller.effective_batches((1, 200))[0], 1)
        self.assertEqual(controller.effective_batches((100, 200))[0], 32)

    def test_q_budget_respects_effective_player_batch(self):
        self.assertEqual(action_value_limit_for_batch(128, 512, 164, 164, 128), 128)
        self.assertEqual(action_value_limit_for_batch(128, 512, 656, 512, 128), 128)
        adjusted = action_value_limit_for_batch(128, 512, 656, 256, 128)
        self.assertEqual(action_value_record_budget(adjusted, 256, 128), 256)

    def test_recovery_clears_old_trial_and_cannot_revert_above_ceiling(self):
        controller = TraversalBatchController((18, 27), 100)
        controller.previous_sizes = [12, 27]
        controller.previous_rates = [0.01, 0.01]
        controller.set_ceilings([12, 16])
        self.assertEqual(controller.batches, [12, 16])
        self.assertEqual(controller.previous_sizes, [None, None])
        for iteration in range(10):
            controller.observe((100, 100),
                [[memory_sample(12)], [memory_sample(16)]], [2, 2], [100, 100])
        self.assertEqual(controller.batches, [12, 16])

    def test_supervisor_halves_last_safe_ceiling_on_repeated_oom(self):
        self.assertEqual(oom_recovery_ceilings([64, 512]), [32, 256])
        self.assertEqual(oom_recovery_ceilings([64, 512], [32, 256]), [16, 128])


if __name__ == "__main__":
    unittest.main()
