import unittest

import numpy as np
import torch

from liars_poker.algo.br_frozen_continuation import FrozenContinuationTrainer, FrozenValueBatchedBestResponse
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.core import GameSpec
from liars_poker.policies.action_conditioned import ActionConditionedQPolicy
from liars_poker.policies.neural import InfosetEncoder, NeuralPolicy


class FrozenContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.spec = GameSpec(ranks=3, suits=2, hand_size=1,
                             claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)

    def test_value_training_leaves_actor_frozen_and_uses_terminal_returns(self):
        opponent = NeuralPolicy(self.spec, hidden_sizes=(8, 8))
        responder = ActionConditionedQPolicy(self.spec, state_hidden_sizes=(8,),
                                             action_hidden_sizes=(8,), embedding_dim=8)
        trainer = FrozenContinuationTrainer(opponent, responder, capacity=256, hidden_sizes=(8,))
        before = [parameter.detach().clone() for model in trainer.q_nets for parameter in model.parameters()]
        for seat in (0, 1):
            features, returns = trainer.collect_values(seat, 64)
            self.assertGreater(len(features), 0)
            self.assertEqual(features.shape[1], InfosetEncoder(self.spec).input_dim)
            self.assertTrue(torch.all((returns == 1) | (returns == -1)))
            trainer.add_values(seat, features, returns)
            self.assertTrue(np.isfinite(trainer.fit_values(seat, steps=2, batch_size=16)))
        after = [parameter for model in trainer.q_nets for parameter in model.parameters()]
        self.assertTrue(all(torch.equal(first, second) for first, second in zip(before, after)))

    def test_oracle_call_leaf_matches_existing_depth_one(self):
        opponent = NeuralPolicy(self.spec, hidden_sizes=(8, 8))
        base = BatchedLimitedBestResponse(opponent, depth=1)
        encoder = InfosetEncoder(self.spec)
        hands = {tuple(encoder.encode(hand, ())[:self.spec.ranks]): index
                 for index, hand in enumerate(base.hands)}

        class CallValues:
            spec = base.spec

            def predict_values(self, features, seat):
                output = []
                for row in features:
                    hand = hands[tuple(row[:self.spec.ranks])]
                    history = sum(1 << claim for claim, bit in enumerate(row[self.spec.ranks:]) if bit)
                    reach = base._reach(history, seat)
                    mass = float((base.blockers[hand] * reach).sum())
                    win = base._win(history, hand, seat, seat, reach) / mass
                    output.append(2 * win - 1)
                return np.asarray(output)

        values = CallValues()
        values.encoder = encoder
        learned = FrozenValueBatchedBestResponse(opponent, values, depth=1)
        for history in (0, 1, 3, 5, 9):
            seat = history.bit_count() % 2
            for hand in range(base.n):
                base._prefetch(history, hand, seat)
                learned._prefetch(history, hand, seat)
                self.assertAlmostEqual(base._plan(history, hand, seat, 1),
                                       learned._plan(history, hand, seat, 1), places=6)

    def test_batched_queries_support_69_claim_history_bits(self):
        spec = GameSpec(ranks=6, suits=4, hand_size=4,
                        claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
                        suit_symmetry=True)
        opponent = NeuralPolicy(spec, hidden_sizes=(8, 8))
        with torch.no_grad():
            for model in (opponent.model_p1, opponent.model_p2):
                torch.nn.init.normal_(model.net[-1].weight, std=0.2)
        base = LimitedBestResponse(opponent, depth=1)
        batched = BatchedLimitedBestResponse(opponent, depth=1)
        histories = [(1 << 64) | 2, 1 << 63, (1 << 68) | (1 << 66)]
        batched._fetch(histories)
        for history in histories:
            np.testing.assert_allclose(base._probs(history), batched._probs(history), atol=1e-6)

    def test_depth_one_choice_values_match_recursive_search(self):
        opponent = NeuralPolicy(self.spec, hidden_sizes=(8, 8))
        base = LimitedBestResponse(opponent, depth=1)
        batched = BatchedLimitedBestResponse(opponent, depth=1)
        for history in (0, 1, 3, 5):
            seat = history.bit_count() % 2
            for hand in range(min(4, base.n)):
                batched._prefetch(history, hand, seat)
                actions, values = batched._depth_one_action_values(history, hand, seat)
                expected = [base._win(history, hand, seat, seat, base._reach(history, seat))
                            if action == -1 else base._next_opponent(
                                history | (1 << action), hand, seat, 1, planning=True)
                            for action in actions]
                np.testing.assert_allclose(values, expected, atol=1e-5)
                self.assertEqual(batched._choice(history, hand, seat),
                                 base._choice(history, hand, seat))


if __name__ == "__main__":
    unittest.main()
