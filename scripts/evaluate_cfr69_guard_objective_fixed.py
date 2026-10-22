"""Paired whole games for constrained response policies against fixed B or J."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts import run_cfr69_guarded_first_response as runner
from scripts.evaluate_cfr69_guard_objective import paired_gain, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=4)
    parser.add_argument("--opponent", choices=["B", "J"], required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--baseline-b", action="store_true",
                        help="Score P22 followed by B with the same deals and seeds")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    panel = [(int(item["c"]), int(item["r"])) for item in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, spec = load_policy(str(runner.B_PATH))
    by_root = {root: runner.action_list(root[1], opening.shape[1]) for root in panel}
    previous = ({} if args.baseline_b else
                runner.saved_response_rows(args.source, panel, by_root, args.iteration))
    candidate = {}
    if not args.baseline_b:
        for c, r in panel:
            policy = np.load(args.candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                             "policy_guard_objective.npy")
            hid, row = runner.make_response_rows((c, r), by_root[(c, r)], policy)
            candidate[hid] = row
    opponent_path = None if args.opponent == "B" else str(runner.J_PATH)
    engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda", opponent=opponent_path)
    pairs, pair_probability = deal_distribution(spec, engine.hands)
    save_json(args.out / "manifest.json", {
        "source": str(args.source), "candidate": str(args.candidate),
        "iteration": args.iteration, "opponent": args.opponent,
        "alphas": args.alphas, "replicates": args.replicates,
        "games_per_replicate": args.games, "shared_seeds": True,
        "baseline_b": args.baseline_b,
    })
    scores = {}
    for alpha in ([0.0] if args.baseline_b else [0.0, *args.alphas]):
        name = "P22_plus_B" if args.baseline_b else f"alpha_{alpha:.2f}"
        rows = {hid: ((1 - alpha) * previous[hid] + alpha * candidate[hid])
                .astype(np.float32) for hid in previous}
        rep_payoffs = []
        for rep in range(args.replicates):
            rng = np.random.default_rng(np.random.SeedSequence([20261020, 991, rep]))
            selected_pairs = rng.choice(len(pairs), size=args.games, p=pair_probability)
            sampled = pairs[selected_pairs]
            h0 = sampled[:, 0].astype(np.uint8)
            h1 = sampled[:, 1].astype(np.uint8)
            opening_draw = rng.random(args.games)
            selected_opening = (np.cumsum(opening[h0], axis=1) <=
                                opening_draw[:, None]).sum(axis=1).astype(np.uint8)
            uniforms = rng.random((args.games, opening.shape[1]), dtype=np.float32)
            result = np.empty(args.games, dtype=np.float32)
            for lo in range(0, args.games, 2048):
                hi = min(lo + 2048, args.games)
                result[lo:hi] = engine.run(
                    h0[lo:hi], h1[lo:hi], selected_opening[lo:hi], uniforms[lo:hi],
                    p1_response_rows=rows)
            rep_payoffs.append(float(result.mean()))
        mean = float(np.mean(rep_payoffs))
        se = float(np.std(rep_payoffs, ddof=1) / np.sqrt(len(rep_payoffs)) / 2)
        score = {"p2_win_probability": (1.0 - mean) / 2,
                 "p2_win_ci95": [(1.0 - mean) / 2 - 1.96 * se,
                                 (1.0 - mean) / 2 + 1.96 * se],
                 "replicate_p1_payoffs": rep_payoffs,
                 "games_per_replicate": args.games}
        scores[name] = score
        result = {"policy": name, "p2_win_probability": score["p2_win_probability"]}
        if alpha and not args.baseline_b:
            result["paired_vs_alpha_0"] = paired_gain(scores["alpha_0.00"], score)
        save_json(args.out / f"score_{name}.json", score)
        save_json(args.out / "summary.json", {"scores": scores, "latest": result})
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
