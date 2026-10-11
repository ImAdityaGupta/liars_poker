#!/usr/bin/env python3
"""Compare the 30-claim learning-rate forks on shared depth-2 sweeps."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "artifacts/cfr_plus_30_5090_archive/evaluation/cfr_plus_30_incoming_evaluations/precise_evaluations/shards"
FORK = ROOT / "artifacts/cfr30_lr5e5_resume_20261009/cfr30_lr5e5_evaluations/precise_evaluations/shards"
DATA = ROOT / "docs/data/cfr_plus_30_claim_first_run_20261003/lr5e5_continuation_paired.json"
FIGURE = ROOT / "docs/figures/experiment_cfr_plus_30_lr5e5_continuation_paired.png"


def compare(minute: int) -> tuple[dict, np.ndarray]:
    control_dir = CONTROL / f"cfr30_5090_lr1e4_fork_0210_20261006_{minute:04d}m_average_policy"
    fork_dir = FORK / f"cfr30_5090_lr5e5_fork_0960_20261007_{minute:04d}m_average_policy"
    common = sorted(
        path.name for path in control_dir.glob("*.npz")
        if path.stem.isdigit() and (fork_dir / path.name).exists()
    )
    if not common:
        raise FileNotFoundError(f"No paired shards at {minute} minutes")
    control_seats = [[], []]
    fork_seats = [[], []]
    for name in common:
        with np.load(control_dir / name) as old, np.load(fork_dir / name) as new:
            if int(old["n_hands"]) != int(new["n_hands"]):
                raise ValueError(f"Hand count differs at {minute} minutes, shard {name}")
            for seat in range(2):
                key = f"seat{seat}"
                if len(old[key]) != len(new[key]):
                    raise ValueError(f"Sweep count differs at {minute} minutes, shard {name}")
                control_seats[seat].append(old[key].astype(np.float64))
                fork_seats[seat].append(new[key].astype(np.float64))
    old_first, old_second = (np.concatenate(rows) for rows in control_seats)
    new_first, new_second = (np.concatenate(rows) for rows in fork_seats)
    difference = (new_first - old_first) + (new_second - old_second)
    mean = float(difference.mean())
    half_width = 1.96 * float(difference.std(ddof=1)) / math.sqrt(len(difference))
    return {
        "training_min": minute,
        "paired_shards": len(common),
        "paired_sweeps": len(difference),
        "control_score": float(old_first.mean() + old_second.mean() - 1),
        "fork_score": float(new_first.mean() + new_second.mean() - 1),
        "fork_minus_control": mean,
        "paired_half_width_95": half_width,
    }, difference


def main() -> None:
    comparisons = [compare(minute) for minute in range(990, 1351, 30)]
    rows = [row for row, _ in comparisons]
    shared_sweeps = min(len(difference) for _, difference in comparisons)
    trajectory_difference = np.stack(
        [difference[:shared_sweeps] for _, difference in comparisons]
    ).mean(axis=0)
    trajectory_mean = float(trajectory_difference.mean())
    trajectory_half_width = (
        1.96 * float(trajectory_difference.std(ddof=1)) / math.sqrt(shared_sweeps)
    )
    DATA.write_text(json.dumps({
        "snapshots": rows,
        "trajectory_average": {
            "paired_sweeps": shared_sweeps,
            "fork_minus_control": trajectory_mean,
            "paired_half_width_95": trajectory_half_width,
        },
    }, indent=2) + "\n", encoding="utf-8")
    minutes = [row["training_min"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    axes[0].plot(minutes, [row["control_score"] for row in rows], "o-", label="1e-4 control", color="#3478B8")
    axes[0].plot(minutes, [row["fork_score"] for row in rows], "o-", label="5e-5 fork", color="#D97706")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Depth-2 discovered exploitability")
    axes[0].legend()
    axes[1].errorbar(
        minutes,
        [row["fork_minus_control"] for row in rows],
        yerr=[row["paired_half_width_95"] for row in rows],
        fmt="o-", capsize=3, color="#8B3E87",
    )
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].set_xlabel("Measured CFR+ training minutes")
    axes[1].set_ylabel("5e-5 minus 1e-4, paired 95% interval")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    fig.savefig(FIGURE, dpi=180)
    print(f"Wrote {DATA} and {FIGURE}")
    print(f"Mean paired trajectory difference: {trajectory_mean:+.6f} +/- {trajectory_half_width:.6f}")


if __name__ == "__main__":
    main()
