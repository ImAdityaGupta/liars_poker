import unittest

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.core import GameSpec
from liars_poker.infoset import CALL
from liars_poker.policies.neural import NeuralPolicy
from scripts.run_cfr69_b_continuation_attacker import Context, continuation
from scripts.run_cfr69_guarded_first_response import OverlayResponder


def scalar_continuation(ctx, hid, h0, h1, uniforms):
    mass = 1.0
    result = 0.0
    for _ in range(ctx.b.k):
        actor = hid.bit_count() & 1
        last = hid.bit_length() - 1
        source = ctx.b if actor else ctx.p1
        row = source._probs(hid)[h1 if actor else h0]
        call = 1.0 if last == ctx.b.k - 1 else float(row[0])
        truth = bool(ctx.b.truth[last][h0, h1])
        result += mass * call * ((-1 if truth else 1) if actor else
                                 (1 if truth else -1))
        mass *= 1.0 - call
        if mass < 1e-12 or last == ctx.b.k - 1:
            break
        claim_weights = row[1:]
        threshold = uniforms[hid.bit_count()] * claim_weights.sum()
        claim = min(int((np.cumsum(claim_weights) <= threshold).sum()), ctx.b.k - 1)
        hid |= 1 << claim
    return result


class BContinuationTests(unittest.TestCase):
    def test_batched_continuation_and_overlay_belief(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        spec = GameSpec(ranks=3, suits=2, hand_size=1,
                        claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
        policy = NeuralPolicy(spec, hidden_sizes=(8, 8))
        ctx = Context.__new__(Context)
        ctx.b = BatchedLimitedBestResponse(policy, depth=1)
        opening = np.zeros((ctx.b.n, ctx.b.k), dtype=np.float32)
        opening[:, 0] = 1.0
        reply_hid = (1 << 0) | (1 << 1)
        reply = np.zeros((ctx.b.n, ctx.b.k + 1), dtype=np.float32)
        reply[:, 3] = 1.0  # P1 always raises claim 2 at this root.
        ctx.p1 = OverlayResponder(policy, opening, {reply_hid: reply})
        ctx.p1._fetch([reply_hid])
        np.testing.assert_array_equal(ctx.p1._probs(reply_hid), reply)

        p2_hand = 0
        later_hid = reply_hid | (1 << 2)
        posterior = ctx.posterior(later_hid, p2_hand)
        expected = ctx.p1.blockers[p2_hand] * opening[:, 0] * reply[:, 3]
        expected /= expected.sum()
        np.testing.assert_allclose(posterior, expected)

        valid = np.flatnonzero(ctx.b.blockers[p2_hand] > 0)[:3]
        hids = np.full(len(valid), reply_hid, dtype=object)
        rng = np.random.default_rng(8)
        uniforms = rng.random((len(valid), ctx.b.k + 1), dtype=np.float32)
        actual = continuation(ctx, hids, valid.astype(np.int16),
                              np.full(len(valid), p2_hand, dtype=np.int16), uniforms)
        expected_values = [scalar_continuation(ctx, int(hid), int(h0), p2_hand, draw)
                           for hid, h0, draw in zip(hids, valid, uniforms)]
        np.testing.assert_allclose(actual, expected_values, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
