"""Summarize paired whole-game J deltas, including rare-event bootstrap."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--triggers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstraps", type=int, default=10000)
    args = parser.parse_args()
    status = json.loads(args.status.read_text(encoding="utf-8"))
    n = int(status["games_per_seat"])
    rows = [json.loads(line) for line in args.triggers.read_text(encoding="utf-8").splitlines()]
    per_game = np.zeros((n, 2), dtype=np.float64)
    by_block = defaultdict(list)
    for row in rows:
        game, seat = int(row["game"]), int(row["seat"])
        delta = float(row["candidate_win_delta"])
        per_game[game, seat] = delta
        block = "full_house_60_62" if int(row["last_claim"]) <= 62 else "quads_63_68"
        by_block[f"seat{seat}_{block}"].append(delta)
    total = per_game.mean(axis=1)
    active = total[total != 0]
    probabilities = np.r_[1 - len(active) / n, np.full(len(active), 1 / n)]
    outcomes = np.r_[0.0, active]
    rng = np.random.default_rng(20261019)
    bootstrap = []
    for _ in range(args.bootstraps):
        counts = rng.multinomial(n, probabilities)
        bootstrap.append(float(counts @ outcomes / n))
    bootstrap = np.asarray(bootstrap)
    baseline = 0.5343366886069781
    result = {
        "games_per_seat": n,
        "trigger_count": len(rows),
        "games_with_nonzero_delta": len(active),
        "delta_mean": float(total.mean()),
        "delta_ci95_normal": status["candidate_win_delta_ci95"],
        "delta_ci95_bootstrap_percentile": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "delta_as_first": float(per_game[:, 0].mean()),
        "delta_as_second": float(per_game[:, 1].mean()),
        "est_modified_win_rate_vs_j": baseline + float(total.mean()),
        "baseline_win_rate_vs_j": baseline,
        "by_block": {key: {
            "triggers": len(values),
            "mean_conditional_delta": float(np.mean(values)),
            "contribution_to_both_seat_win_rate": float(np.sum(values) / (2 * n)),
        } for key, values in sorted(by_block.items())},
        "largest_losses": sorted(rows, key=lambda row: row["candidate_win_delta"])[:5],
        "largest_gains": sorted(rows, key=lambda row: row["candidate_win_delta"],
                                reverse=True)[:5],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "delta_mean", "delta_ci95_bootstrap_percentile", "by_block")}, indent=2))


if __name__ == "__main__":
    main()
