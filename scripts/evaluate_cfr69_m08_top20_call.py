"""Paired M08 evaluation of top-10 and top-20 Call-leaf P2 searches."""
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

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.evaluate_cfr69_m08_top10_b_leaf import interval, play_batched
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.evaluate_cfr69_selective_two_step import (
    TwoStepOverlay, improved_first_choice, save_choice_cache,
)
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--top10-choices", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=131_072)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--min-opening-mass", type=float, default=.02)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--audit-search", action="store_true",
                    help="Recompute choices and record how many raises passed the prefetch cap")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    n, k = len(engine.hands), engine.n_claims
    opening, response_rows = load_snapshot(args.snapshot, n, k)
    pairs, pair_weights = deal_distribution(spec, engine.hands)
    hand_weights = np.bincount(pairs[:, 0], weights=pair_weights, minlength=n)
    opening_mass = hand_weights @ opening
    eligible = set(np.flatnonzero(opening_mass >= args.min_opening_mass).tolist())
    d1 = OverlayResponder(base, opening, response_rows, cache_size=80_000)
    d2 = TwoStepOverlay(base, opening, response_rows, epsilon=.005)
    engine.responder = d1
    engine.batch_responder = True
    engine.responder_history_batch_size = 32

    # Same RNG order and seed as the saved top-10 full131072 evaluation.
    rng = np.random.default_rng(args.seed)
    dealt = pairs[rng.choice(len(pairs), size=args.games, p=pair_weights)]
    h0, h1 = dealt[:, 0].astype(np.uint8), dealt[:, 1].astype(np.uint8)
    claims = sample_opening(opening, h0, rng.random(args.games))
    draws = rng.random((args.games, k), dtype=np.float32)
    keys = sorted({(int(claim), int(hand)) for claim, hand in zip(claims, h1)
                   if int(claim) in eligible})
    top10 = np.load(args.top10_choices)
    if top10.shape != (k, n) or any(top10[c, h] == -2 for c, h in keys):
        raise ValueError("Top-10 choice table missing a sampled eligible state")
    choice_path = args.output / "top20_first_choices.npy"
    top20 = (np.load(choice_path) if choice_path.exists()
             else np.full((k, n), -2, dtype=np.int16))
    if top20.shape != (k, n):
        raise ValueError("Top-20 choice table shape mismatch")

    if args.audit_search:
        searched = []
        changed = 0
        began = time.perf_counter()
        for claim, hand in keys:
            action, info = improved_first_choice(d1, d2, claim, hand, 20, 6000)
            searched.append(info["searched_raises"])
            changed += int(action != top10[claim, hand])
        result = {"states": len(keys), "searched_raises_total": int(sum(searched)),
                  "searched_raises_min": int(min(searched)),
                  "searched_raises_median": float(np.median(searched)),
                  "searched_raises_max": int(max(searched)),
                  "states_with_more_than_10_searched": int(sum(v > 10 for v in searched)),
                  "changed_choices": changed,
                  "audit_seconds": time.perf_counter() - began}
        write_json(args.output / "search_audit.json", result)
        print(json.dumps(result), flush=True)
        return

    start = time.perf_counter()
    baseline = play_batched(engine, h0, h1, claims, draws, response_rows, args.batch)
    search_start = time.perf_counter()
    for index, (claim, hand) in enumerate(keys):
        if top20[claim, hand] == -2:
            top20[claim, hand], _ = improved_first_choice(
                d1, d2, claim, hand, 20, 6000)
        if (index + 1) % 10 == 0 or index + 1 == len(keys):
            save_choice_cache(choice_path, top20)
            progress = {"status": "searching", "states_done": index + 1,
                        "states_total": len(keys),
                        "search_seconds": time.perf_counter() - search_start}
            write_json(args.output / "progress.json", progress)
            print(json.dumps(progress), flush=True)

    original = {(claim, hand): int(engine.root_choices[claim, hand])
                for claim, hand in keys}
    returns = {"D1": baseline}
    for name, choices in (("top10_call", top10), ("top20_call", top20)):
        for claim, hand in keys:
            engine.root_choices[claim, hand] = choices[claim, hand]
        returns[name] = play_batched(engine, h0, h1, claims, draws,
                                     response_rows, args.batch)
    for (claim, hand), action in original.items():
        engine.root_choices[claim, hand] = action

    scores = {}
    for name, values in returns.items():
        wins = (1 + values.astype(np.float64)) / 2
        scores[name] = {"p1_win": float(wins.mean()), "p1_win_ci95": interval(wins)}
        if name != "D1":
            change = (values - baseline) / 2
            scores[name]["paired_p1_change_vs_d1"] = float(change.mean())
            scores[name]["paired_change_ci95"] = interval(change)
    change = (returns["top20_call"] - returns["top10_call"]) / 2
    result = {"target": "M08+B", "games": args.games, "seed": args.seed,
              "eligible_claims": sorted(eligible),
              "eligible_opening_mass": float(opening_mass[list(eligible)].sum()),
              "states_searched": len(keys),
              "top20_changed_choices": int(sum(top20[c, h] != top10[c, h]
                                               for c, h in keys)),
              "scores": scores,
              "top20_minus_top10_p1_change": float(change.mean()),
              "top20_minus_top10_p1_change_ci95": interval(change),
              "search_seconds": time.perf_counter() - search_start,
              "total_seconds": time.perf_counter() - start}
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "progress.json", {"status": "complete", **result})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
