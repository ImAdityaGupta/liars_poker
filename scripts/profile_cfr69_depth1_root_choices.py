"""Time generation of depth-one P2 actions after selected opening claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from liars_poker.infoset import CALL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opening-start", type=int, default=0)
    parser.add_argument("--opening-stop", type=int, default=2)
    parser.add_argument("--hands", type=int, default=126)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, _ = load_policy(str(args.base))
    policy.device = torch.device(args.device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(policy.device)
    policy.eval()
    responder = BatchedLimitedBestResponse(policy, depth=1, cache_size=25000,
                                            max_batch_histories=128)
    start = time.perf_counter()
    for claim in range(args.opening_start, args.opening_stop):
        t0 = time.perf_counter()
        choices = [responder._choice(1 << claim, hand, 1)
                   for hand in range(min(args.hands, responder.n))]
        print(json.dumps({"claim": claim, "hands": len(choices),
                          "elapsed_s": time.perf_counter() - t0,
                          "call_count": sum(action == CALL for action in choices),
                          "total_elapsed_s": time.perf_counter() - start,
                          "network_rows": responder.network_rows,
                          "cache": responder._probs.cache_info()._asdict()}),
              flush=True)


if __name__ == "__main__":
    main()
