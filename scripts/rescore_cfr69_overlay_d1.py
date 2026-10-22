"""Rescore saved composite P1 targets after fixing overlay prefetch in D1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts import run_cfr69_guarded_first_response as runner
from scripts.run_cfr69_b_continuation_attacker import Context, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["unguarded100", "guarded100", "guarded200", "range_mix",
                                             "p01", "p02", "p03", "p04", "mix25", "mix50"],
                        required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--games", type=int, default=16384)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    ctx = Context(args.target if args.target not in ("p01", "p02", "p03", "p04", "mix25", "mix50")
                  else "p22_b", "cuda")
    if args.target in ("p01", "p02", "p03", "p04", "mix25", "mix50"):
        panel = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
        roots = [(int(item["c"]), int(item["r"])) for item in
                 panel["panels"]["100"]["roots"]]
        source = Path("artifacts/cfr69_guarded_first_response_v2_20261020")
        candidate = Path("artifacts/cfr69_guard_objective_20261020_full")
        alpha = {"p01": 0.0, "p02": 0.0, "p03": 0.0,
                 "p04": 0.0, "mix25": 0.25, "mix50": 0.5}[args.target]
        iteration = int(args.target[1:]) if args.target.startswith("p") else 4
        for c, r in roots:
            actions = runner.action_list(r, ctx.b.k)
            old = np.load(source / "roots" / f"c{c:02d}_r{r:02d}" /
                          f"policy_P{iteration:02d}.npy")
            new = np.load(candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                          "policy_guard_objective.npy")
            hid, row = runner.make_response_rows((c, r), actions,
                                                  (1 - alpha) * old + alpha * new)
            ctx.rows[hid] = row
    args.out.mkdir(parents=True, exist_ok=True)
    runner.RUN = args.out
    runner.EVAL_REPS = args.replicates
    runner.EVAL_GAMES = args.games
    score, _ = runner.fresh_responder_score(
        None, ctx.spec, ctx.opening, ctx.rows, ctx.base)
    save_json(args.out / "score.json", score)
    print({"target": args.target, "p1_win": 1-score["p2_win_probability"],
           "seconds": score["seconds"]}, flush=True)


if __name__ == "__main__":
    main()
