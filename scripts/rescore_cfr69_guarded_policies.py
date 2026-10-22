"""Independent, paired whole-game rescore of saved guarded first responses.

This reads policies from an active run without changing its worker or artifacts.
All policies use the same sampled deals and random seeds, but each receives its
own freshly computed depth-one P2 responder.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def paired_gain(first: dict, second: dict) -> dict:
    """P1 win-rate gain for second over first, using matching replicate seeds."""
    a = np.asarray(first["replicate_p1_payoffs"], dtype=np.float64)
    b = np.asarray(second["replicate_p1_payoffs"], dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Replicate counts differ")
    gains = (b - a) / 2.0
    mean = float(gains.mean())
    se = float(gains.std(ddof=1) / np.sqrt(len(gains)))
    return {"p1_win_rate_gain": mean,
            "approx_95_ci": [mean - 1.96 * se, mean + 1.96 * se],
            "replicates": len(gains)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--games-per-replicate", type=int, default=16384)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    runner.RUN = args.out_dir
    runner.EVAL_REPS = args.replicates
    runner.EVAL_GAMES = args.games_per_replicate
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.out_dir / "manifest.json", {
        "source_run": str(args.run_dir), "iterations": args.iterations,
        "replicates": args.replicates,
        "games_per_replicate": args.games_per_replicate,
        "opponent": "fresh full-game depth-one P2 responder per P1 policy",
        "shared_seeds": True,
    })

    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"]))
             for x in panel_doc["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base_policy, spec = load_policy(str(runner.B_PATH))
    base_policy.device = torch.device("cuda")
    base_policy.model_p1.to(base_policy.device)
    base_policy.model_p2.to(base_policy.device)
    base_policy.eval()
    actions_by_root = {root: runner.action_list(root[1], opening.shape[1])
                       for root in panel}

    scores: dict[int, dict] = {}
    for iteration in args.iterations:
        if iteration < 0:
            raise ValueError("Iteration must be nonnegative")
        target = args.out_dir / f"score_P{iteration:02d}.json"
        if target.exists():
            score = json.loads(target.read_text(encoding="utf-8"))
        else:
            if iteration:
                completed = args.run_dir / f"iteration_{iteration:02d}" / "summary.json"
                if not completed.exists():
                    raise FileNotFoundError(f"Iteration has not completed: {completed}")
                response_rows = runner.saved_response_rows(
                    args.run_dir, panel, actions_by_root, iteration)
            else:
                response_rows = {}
            print(json.dumps({"starting_policy": iteration}), flush=True)
            score, responder = runner.fresh_responder_score(
                None, spec, opening, response_rows, base_policy)
            save_json(target, score)
            print(json.dumps({"completed_policy": iteration,
                              "p2_win_probability": score["p2_win_probability"],
                              "seconds": score["seconds"]}), flush=True)
            del responder, response_rows
            gc.collect()
            torch.cuda.empty_cache()
        scores[iteration] = score

    comparisons = {}
    for first, second in zip(args.iterations, args.iterations[1:]):
        comparisons[f"P{first:02d}_to_P{second:02d}"] = paired_gain(
            scores[first], scores[second])
    save_json(args.out_dir / "summary.json", {
        "scores": {f"P{iteration:02d}": score for iteration, score in scores.items()},
        "paired_gains": comparisons,
    })
    print(json.dumps({"completed": True, "paired_gains": comparisons}), flush=True)


if __name__ == "__main__":
    main()
