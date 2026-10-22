"""Fixed-P2 crossplay and first-response-root attribution for 69 claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_b_continuation_attacker import Context, save_json
from scripts.run_cfr69_panel_extension_first_only import response_rows


TARGETS = ("p22_b", "p01", "p04", "guarded100")


def policy_rows(target: str, roots: list[tuple[int, int]], k: int) -> dict[int, np.ndarray]:
    if target == "p22_b":
        return {}
    if target == "guarded100":
        return response_rows(Path("artifacts/cfr69_guard_objective_20261020_full"),
                             roots, k)
    iteration = {"p01": 1, "p04": 4}[target]
    actions = {root: runner.action_list(root[1], k) for root in roots}
    return runner.saved_response_rows(
        Path("artifacts/cfr69_guarded_first_response_v2_20261020"),
        roots, actions, iteration)


def estimate(values: np.ndarray) -> dict[str, object]:
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker", choices=TARGETS, required=True)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, required=True)
    parser.add_argument("--replicates", type=int, default=16)
    parser.add_argument("--games", type=int, default=16384)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if "p22_b" not in args.targets:
        parser.error("--targets must include p22_b as paired control")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    ctx = Context("p22_b", "cuda")
    panel = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    roots = [(int(x["c"]), int(x["r"])) for x in panel["panels"]["100"]["roots"]]
    rows = {target: policy_rows(target, roots, ctx.b.k) for target in set(args.targets)
            | {args.attacker}}
    responder = runner.OverlayResponder(ctx.base, ctx.opening,
                                        rows[args.attacker], cache_size=300_000)
    engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda")
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = runner.HISTORY_BATCH

    k = responder.k
    n = responder.n
    root_choices = np.full((k, n), -2, dtype=np.int16)
    for c in range(k):
        root_choices[c] = responder.depth_one_choices_many(
            [1 << c] * n, np.arange(n), 1,
            history_batch_size=runner.HISTORY_BATCH)
    engine.root_choices = root_choices
    pairs, pair_probability = deal_distribution(ctx.spec, responder.hands)
    rep_win = {target: [] for target in args.targets}
    rep_delta = {target: [] for target in args.targets if target != "p22_b"}
    root_count = np.zeros(k*k, dtype=np.int64)
    root_sum = {target: np.zeros(k*k, dtype=np.float64) for target in rep_delta}
    hand_count = np.zeros(n, dtype=np.int64)
    hand_sum = {target: np.zeros(n, dtype=np.float64) for target in rep_delta}
    outside_max = {target: 0.0 for target in rep_delta}
    selected_roots = set(roots)
    started = time.monotonic()
    for rep in range(args.replicates):
        rng = np.random.default_rng(np.random.SeedSequence([20261020, 991, rep]))
        ids = rng.choice(len(pairs), size=args.games, p=pair_probability)
        sampled = pairs[ids]
        h0 = sampled[:, 0].astype(np.uint8)
        h1 = sampled[:, 1].astype(np.uint8)
        draw = rng.random(args.games)
        opening = (np.cumsum(ctx.opening[h0], axis=1) <= draw[:, None]).sum(axis=1)
        uniforms = rng.random((args.games, k), dtype=np.float32)
        first_reply = root_choices[opening, h1]
        in_panel = np.fromiter(((int(c), int(r)) in selected_roots
                                for c, r in zip(opening, first_reply)),
                               dtype=bool, count=args.games)
        root_id = opening.astype(np.int64)*k + first_reply.astype(np.int64)
        root_count += np.bincount(root_id[in_panel], minlength=k*k)
        hand_count += np.bincount(h1[in_panel], minlength=n)
        returns = {target: np.empty(args.games, dtype=np.float32)
                   for target in args.targets}
        for target in args.targets:
            for lo in range(0, args.games, 2048):
                hi = min(args.games, lo+2048)
                returns[target][lo:hi] = engine.run(
                    h0[lo:hi], h1[lo:hi], opening[lo:hi].astype(np.uint8),
                    uniforms[lo:hi], p1_response_rows=rows[target])
            rep_win[target].append(float((1+returns[target].mean())/2))
        baseline = returns["p22_b"]
        for target in rep_delta:
            delta = (returns[target].astype(np.float64) - baseline)/2
            rep_delta[target].append(float(delta.mean()))
            root_sum[target] += np.bincount(root_id[in_panel], weights=delta[in_panel],
                                            minlength=k*k)
            hand_sum[target] += np.bincount(h1[in_panel], weights=delta[in_panel],
                                            minlength=n)
            if (~in_panel).any():
                outside_max[target] = max(outside_max[target],
                                          float(np.max(np.abs(delta[~in_panel]))))
        print(json.dumps({"replicate": rep+1, "total": args.replicates,
                          "seconds": round(time.monotonic()-started, 1),
                          "latest_p1_win": {t: round(rep_win[t][-1], 6)
                                            for t in args.targets}}), flush=True)

    scores = {target: estimate(np.asarray(values, dtype=np.float64))
              for target, values in rep_win.items()}
    differences = {target: estimate(np.asarray(values, dtype=np.float64))
                   for target, values in rep_delta.items()}
    total_games = args.replicates*args.games
    attribution = {}
    for target in rep_delta:
        root_records = []
        for c, r in roots:
            idx = c*k+r
            root_records.append({"c": c, "r": r, "games": int(root_count[idx]),
                                 "reach": float(root_count[idx]/total_games),
                                 "whole_game_p1_delta": float(root_sum[target][idx]/total_games),
                                 "conditional_p1_delta": float(root_sum[target][idx]/root_count[idx])
                                 if root_count[idx] else None})
        root_records.sort(key=lambda x: x["whole_game_p1_delta"])
        hand_records = [{"hand": h, "games_at_panel": int(hand_count[h]),
                         "whole_game_p1_delta": float(hand_sum[target][h]/total_games)}
                        for h in range(n)]
        hand_records.sort(key=lambda x: x["whole_game_p1_delta"])
        attribution[target] = {"roots": root_records, "p2_hands": hand_records,
                               "outside_panel_max_abs_difference": outside_max[target],
                               "root_contribution_sum": float(sum(x["whole_game_p1_delta"]
                                                                 for x in root_records))}
    output = {"attacker": args.attacker, "targets": args.targets,
              "replicates": args.replicates, "games_per_replicate": args.games,
              "p1_win": scores, "candidate_minus_p22_b": differences,
              "replicate_p1_win": rep_win, "replicate_difference": rep_delta,
              "elapsed_seconds": time.monotonic()-started,
              "network_rows": int(responder.network_rows),
              "root_attribution": attribution}
    save_json(args.out / "result.json", output)
    print(json.dumps({"attacker": args.attacker, "p1_win": scores,
                      "candidate_minus_p22_b": differences,
                      "seconds": round(output["elapsed_seconds"], 1)}), flush=True)


if __name__ == "__main__":
    main()
