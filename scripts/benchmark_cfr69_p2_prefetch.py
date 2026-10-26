"""Measure P2 B probability prefetch batch size with identical histories."""
from __future__ import annotations

import argparse
from itertools import combinations, islice
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--histories", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(1)
    triples = list(islice(combinations(range(69), 3), args.histories // 2))
    quintuples = list(islice(combinations(range(69), 5),
                            args.histories - len(triples)))
    hids = [sum(1 << claim for claim in row) for row in triples + quintuples]
    reference = None
    for batch_size in (32, 64, 128, 256, 512):
        policy = FirstReplyBPolicy(args.blueprint, args.snapshot,
                                   prefetch_histories=batch_size)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        policy.prefetch(hids)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output = np.stack([policy.probabilities_for_hid(h) for h in hids])
        maximum = 0.0 if reference is None else float(
            np.max(np.abs(reference - output)))
        if reference is None:
            reference = output
        print(json.dumps({"batch_histories": batch_size,
                          "histories": len(hids), "seconds": elapsed,
                          "queries": policy.prefetch_queries,
                          "network_rows": policy.prefetch_network_rows,
                          "peak_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20),
                          "max_probability_difference": maximum}), flush=True)


if __name__ == "__main__":
    main()
