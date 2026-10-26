"""Check the new P1-responder rollout against the existing B-vs-B responder."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.build_cfr69_p2_leaf_table import p1_call_value
from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.run_cfr69_nested_table_first import fallback_policy_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, _ = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to("cuda")
    base.model_p2.to("cuda")
    base.eval()
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    histories = np.arange(engine.n_claims, dtype=np.uint8)[:, None]
    first = fallback_policy_rows(engine, 1, histories).cpu().numpy()
    np.save(args.output / "p2_first.npy", first)
    custom = FirstReplyBPolicy(args.blueprint, args.output)
    responder = CustomBatchedBR(custom, depth=1, cache_size=8000)
    plain = BatchedLimitedBestResponse(base, depth=1, cache_size=8000)
    pair = np.load(args.base_table / "hand_pairs.npy")[:32]
    hid = sum(1 << i for i in (0, 10, 20, 30))
    hands = np.arange(len(engine.hands))
    choice_custom = responder.depth_one_choices_many([hid] * len(hands), hands, 0)
    choice_plain = plain.depth_one_choices_many([hid] * len(hands), hands, 0)
    if not np.array_equal(choice_custom, choice_plain):
        raise AssertionError("B-first custom P2 policy changes P1 depth-one choices")
    uniforms = np.random.default_rng(9).random((len(pair), engine.n_claims),
                                                dtype=np.float32)
    engine.responder = responder
    engine.batch_responder = True
    custom_values = run_prefix(engine, pair[:, 0], pair[:, 1], 0, 10,
                               np.full(len(pair), 20, np.uint8), uniforms,
                               responder_seat=0)
    baseline_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    baseline_engine.responder = plain
    baseline_engine.batch_responder = True
    plain_values = run_prefix(baseline_engine, pair[:, 0], pair[:, 1], 0, 10,
                              np.full(len(pair), 20, np.uint8), uniforms,
                              responder_seat=0)
    if not np.allclose(custom_values, plain_values, atol=1e-6, rtol=0):
        raise AssertionError("P1 responder continuation differs from B baseline")
    call = p1_call_value(engine, (0, 10, 20), pair)
    row = custom.probabilities_for_hid(
        (1 << 0) | (1 << 10) | (1 << 20))[pair[:, 1]]
    truth = engine.truth.cpu().numpy()
    signs = np.where(truth[:, pair[:, 0], pair[:, 1]], 1, -1)
    expected = row[:, 0] * signs[20]
    expected += (row[:, 22:] * -signs[21:].T).sum(axis=1)
    if not np.allclose(call, expected, atol=1e-5, rtol=0):
        raise AssertionError("Exact P1 Call/B value differs from direct enumeration")
    print({"P1_depth_one_choices_matched": len(hands),
           "rollout_rows_matched": len(pair),
           "call_rows_matched": len(pair)})


if __name__ == "__main__":
    main()
