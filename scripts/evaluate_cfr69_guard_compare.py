"""Paired whole-game comparison of P04, LP, and enlarged-menu LP variants."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.evaluate_cfr69_guard_objective import paired_gain, save_json


def response_rows(panel, actions, root, filename):
    result = {}
    for c, r in panel:
        policy = np.load(root / "roots" / f"c{c:02d}_r{r:02d}" / filename)
        hid, full = runner.make_response_rows((c, r), actions[(c, r)], policy)
        result[hid] = full
    return result


def fixed_score(engine, spec, opening, rows, reps, games):
    pairs, probability = deal_distribution(spec, engine.hands)
    payoffs = []
    for rep in range(reps):
        rng = np.random.default_rng(np.random.SeedSequence([20261020, 991, rep]))
        selected = pairs[rng.choice(len(pairs), size=games, p=probability)]
        h0 = selected[:, 0].astype(np.uint8)
        h1 = selected[:, 1].astype(np.uint8)
        opening_draw = rng.random(games)
        claim = (np.cumsum(opening[h0], axis=1) <= opening_draw[:, None]).sum(axis=1).astype(np.uint8)
        uniforms = rng.random((games, opening.shape[1]), dtype=np.float32)
        returns = np.empty(games, dtype=np.float32)
        for lo in range(0, games, 2048):
            hi = min(lo + 2048, games)
            returns[lo:hi] = engine.run(h0[lo:hi], h1[lo:hi], claim[lo:hi],
                                        uniforms[lo:hi], p1_response_rows=rows)
        payoffs.append(float(returns.mean()))
    mean = float(np.mean(payoffs))
    se = float(np.std(payoffs, ddof=1) / np.sqrt(len(payoffs)) / 2)
    return {"p2_win_probability": (1.0 - mean) / 2,
            "p2_win_ci95": [(1.0 - mean) / 2 - 1.96 * se,
                             (1.0 - mean) / 2 + 1.96 * se],
            "replicate_p1_payoffs": payoffs, "games_per_replicate": games}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opponent", choices=["D1", "J", "B"], required=True)
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--games", type=int, default=8192)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner.RUN = args.out
    runner.EVAL_REPS = args.replicates
    runner.EVAL_GAMES = args.games
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, spec = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    actions = {(c, r): runner.action_list(r, opening.shape[1]) for c, r in panel}
    variants = {
        "P04": response_rows(panel, actions, args.source, "policy_P04.npy"),
        "LP_old": response_rows(panel, actions, args.candidate, "policy_guard_objective.npy"),
        "LP_guarded_new": response_rows(panel, actions, args.solve, "policy_guarded.npy"),
        "LP_unguarded_new": response_rows(panel, actions, args.solve, "policy_unguarded.npy"),
    }
    save_json(args.out / "manifest.json", {
        "source": str(args.source), "candidate": str(args.candidate),
        "solve": str(args.solve), "opponent": args.opponent,
        "replicates": args.replicates, "games_per_replicate": args.games,
        "same_deals_and_rng_seeds": True,
        "D1": "fresh full-game depth-one P2 responder for each P1 policy",
    })
    if args.opponent == "D1":
        engine = None
    else:
        engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda",
                                       opponent=str(runner.J_PATH) if args.opponent == "J" else None)
    scores = {}
    for name, rows in variants.items():
        score_path = args.out / f"score_{name}.json"
        if score_path.exists():
            score = json.loads(score_path.read_text(encoding="utf-8"))
        elif args.opponent == "D1":
            score, responder = runner.fresh_responder_score(None, spec, opening, rows, base)
            save_json(score_path, score)
            del responder
            gc.collect()
            torch.cuda.empty_cache()
        else:
            score = fixed_score(engine, spec, opening, rows, args.replicates, args.games)
            save_json(score_path, score)
        scores[name] = score
        result = {"policy": name, "p2_win_probability": score["p2_win_probability"]}
        if name != "LP_old":
            result["paired_P1_gain_vs_LP_old"] = paired_gain(scores["LP_old"], score) if "LP_old" in scores else None
        if name == "LP_unguarded_new":
            result["paired_P1_gain_vs_new_guarded"] = paired_gain(scores["LP_guarded_new"], score)
        save_json(args.out / "summary.json", {"scores": scores, "latest": result})
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
