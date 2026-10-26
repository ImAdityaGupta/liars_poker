"""Play the P1 early policy optimized against Q's frozen D1 leaf column."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--responder-snapshot", type=Path, required=True)
    ap.add_argument("--defender-snapshot", type=Path, required=True)
    ap.add_argument("--early-policy", type=Path, required=True)
    ap.add_argument("--games", type=int, default=65536)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    policy = FirstReplyBPolicy(args.blueprint, args.responder_snapshot,
                               prefetch_histories=128)
    responder = CustomBatchedBR(policy, depth=1, cache_size=8000)
    engine = policy.engine
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    saved = np.load(args.early_policy)
    opening = saved["opening"].astype(np.uint8)
    response = torch.as_tensor(saved["response"].astype(np.int64), device="cuda")
    original = engine._response_actions

    def choose(history, last, hand, depth, seat=1):
        if seat == 0 and depth == 1:
            first = history.argmax(dim=1)
            return response[first, last, hand]
        return original(history, last, hand, depth, seat)

    engine._response_actions = choose
    first_table = torch.as_tensor(np.load(args.defender_snapshot / "p2_first.npy"),
                                  device="cuda")
    pairs, weights = deal_distribution(policy.spec, responder.hands)
    rng = np.random.default_rng(args.seed)
    returns = []
    started = time.perf_counter()
    for at in range(0, args.games, args.batch):
        count = min(args.batch, args.games-at)
        sample = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0 = sample[:, 0].astype(np.uint8)
        h1 = sample[:, 1].astype(np.uint8)
        draws = rng.random((count, policy.k), dtype=np.float32)
        returns.append(engine.run(h0, h1, opening[h0], draws,
                                  responder_seat=0, p2_first_table=first_table))
        if (at + count) % 16384 == 0:
            print(json.dumps({"games": at+count, "seconds": time.perf_counter()-started}),
                  flush=True)
    values = np.concatenate(returns)
    win = float((1+values.mean())/2)
    se = float(values.std(ddof=1)/(2*np.sqrt(len(values))))
    result = {"p1_win": win, "p2_win": 1-win,
              "p2_win_ci95": [1-win-1.96*se, 1-win+1.96*se],
              "games": len(values), "seconds": time.perf_counter()-started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
