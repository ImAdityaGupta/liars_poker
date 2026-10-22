"""Project full continuation-column work from checkpointed worker timings."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import nnls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--base", type=int, default=330)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    triples = list(combinations(range(69), 3))
    bins = [(2, 9), (10, 19), (20, 29), (30, 39), (40, 49),
            (50, 59), (60, 68)]
    samples: dict[tuple[int, int], list[float]] = defaultdict(list)
    design = []
    smooth_design = []
    durations = []
    overheads = []
    all_blocks = 0
    latest_worker_entries = []
    for worker in range(args.workers):
        entries = []
        for line in (args.logs / f"worker_{worker}.log").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "completed_items" in row:
                entries.append(row)
        if entries:
            latest_worker_entries.append(entries[-1])
        # The first block includes a duplicate full continuation correctness check.
        for previous, current in zip(entries, entries[1:]):
            begin = int(previous["completed_items"])
            end = int(current["completed_items"])
            positions = [args.base + worker + args.workers * item
                         for item in range(begin, end)]
            latest = [triples[pos][2] for pos in positions]
            seconds = float(current["elapsed_seconds"] - previous["elapsed_seconds"])
            overheads.append(seconds - (current["first_choice_seconds_session"] -
                                         previous["first_choice_seconds_session"]) -
                             (current["rollout_seconds_session"] -
                              previous["rollout_seconds_session"]))
            if not positions or seconds < 0:
                continue
            all_blocks += 1
            design.append([sum(lo <= claim <= hi for claim in latest)
                           for lo, hi in bins])
            smooth_design.append([sum((69 - claim) ** power for claim in latest)
                                  for power in range(4)])
            durations.append(seconds)
            for lo, hi in bins:
                count = sum(lo <= claim <= hi for claim in latest)
                if count == len(latest):
                    samples[(lo, hi)].append(seconds / count)
                    break
    results = []
    for lo, hi in bins:
        values = sorted(samples[(lo, hi)])
        frequency = sum(lo <= triple[2] <= hi for triple in triples)
        results.append({"last_claim": f"{lo}-{hi}", "training_blocks": len(values),
                        "full_histories": frequency,
                        "seconds_per_history_median": median(values) if values else None,
                        "seconds_per_history_mean": sum(values) / len(values) if values else None})
    coefficients, _ = nnls(np.asarray(design, dtype=float),
                           np.asarray(durations, dtype=float))
    for item, coefficient in zip(results, coefficients):
        item["fitted_seconds_per_history"] = float(coefficient)
    projected = sum(x["full_histories"] * x["fitted_seconds_per_history"]
                    for x in results)
    smooth_coefs, _ = nnls(np.asarray(smooth_design, dtype=float),
                           np.asarray(durations, dtype=float))
    smooth_predicted = [sum(coef * sum((69 - triple[2]) ** power
                                      for triple in triples)
                            for power, coef in enumerate(smooth_coefs))]
    fitted = np.asarray(smooth_design) @ smooth_coefs
    fit_error = float(np.sqrt(np.mean((fitted - np.asarray(durations)) ** 2)))
    by_worker = []
    for worker in range(args.workers):
        positions = range(args.base + worker, len(triples), args.workers)
        by_worker.append(sum(sum(coef * (69 - triples[pos][2]) ** power
                                 for power, coef in enumerate(smooth_coefs))
                             for pos in positions))
    print(json.dumps({"blocks_used": all_blocks, "bins": results,
                      "projected_worker_seconds": projected,
                      "projected_wall_hours_at_8_workers": projected / 8 / 3600,
                      "smooth_coefs": smooth_coefs.tolist(),
                      "smooth_projection_hours_at_8_workers": smooth_predicted[0] / 8 / 3600,
                      "smooth_block_rmse_seconds": fit_error,
                      "predicted_full_worker_seconds": by_worker,
                      "predicted_worker_finish_spread_seconds": max(by_worker)-min(by_worker),
                      "measured_first_choice_seconds": sum(x["first_choice_seconds_session"]
                                                           for x in latest_worker_entries),
                      "measured_rollout_seconds": sum(x["rollout_seconds_session"]
                                                      for x in latest_worker_entries),
                      "measured_worker_elapsed_seconds": sum(x["elapsed_seconds"]
                                                             for x in latest_worker_entries),
                      "block_other_seconds_quantiles": np.quantile(overheads, [0, .5, .9, 1]).tolist()},
                     indent=2))


if __name__ == "__main__":
    main()
