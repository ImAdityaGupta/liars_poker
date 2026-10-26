"""Compare Q fetch paths' P1 depth-one choices for one public root and hand."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy, VectorizedFirstReplyBR
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--hand", type=int, default=27)
    args = parser.parse_args()
    root = (0, 4, 5)
    base = sum(1 << c for c in root)
    raises = list(range(6, 69))
    hids = [base | (1 << claim) for claim in raises]
    hands = np.full(len(hids), args.hand, dtype=np.int64)
    outcomes = {}
    second = {}
    second_keys = None
    for mode in ("original", "vectorized"):
        opponent = FirstReplyBPolicy(args.blueprint, args.snapshot)
        br = (CustomBatchedBR(opponent, depth=1, cache_size=8000)
              if mode == "original" else
              VectorizedFirstReplyBR(opponent, depth=1, cache_size=8000,
                                     max_batch_histories=512))
        choices = br.depth_one_choices_many(hids, hands, 0,
                                            history_batch_size=32)
        outcomes[mode] = {claim: int(choice)
                          for claim, choice in zip(raises, choices)}
        if second_keys is None:
            second_keys = [(b, first, c)
                           for b, first in outcomes[mode].items() if first >= 0
                           for c in range(first + 1, 69)]
        second_hids = [base | (1 << b) | (1 << first) | (1 << c)
                       for b, first, c in second_keys]
        second_choices = br.depth_one_choices_many(
            second_hids, np.full(len(second_hids), args.hand, dtype=np.int64),
            0, history_batch_size=32)
        second[mode] = {key: int(choice)
                        for key, choice in zip(second_keys, second_choices)}
        target = base | (1 << 7) | (1 << 9) | (1 << 11)
        br._prefetch(target, args.hand, 0)
        actions, values = br._depth_one_action_values(target, args.hand, 0)
        leaders = np.argsort(values)[-5:][::-1]
        print(json.dumps({"mode": mode, "target_history": [0, 4, 5, 7, 9, 11],
                          "top_action_values": [
                              {"action": int(actions[i]), "value": float(values[i])}
                              for i in leaders]}), flush=True)
        print(json.dumps({"mode": mode, "first_choices": outcomes[mode],
                          "second_histories": len(second_keys)}), flush=True)
        del br, opponent
    changed = [claim for claim in raises
               if outcomes["original"][claim] != outcomes["vectorized"][claim]]
    print(json.dumps({"hand": args.hand, "different_first_response_claims": changed,
                      "different_count": len(changed)}), flush=True)
    second_changed = [{"history": key, "original": second["original"][key],
                       "vectorized": second["vectorized"][key]}
                      for key in second_keys
                      if second["original"][key] != second["vectorized"][key]]
    print(json.dumps({"different_second_response_count": len(second_changed),
                      "different_second_responses": second_changed[:50]}), flush=True)


if __name__ == "__main__":
    main()
