"""On-demand guarded CFR+ pilot at one P1 response public root.

Only the selected root's continuation values are generated. The local game is
P1 call/raise, then P2's menu choice after a raise. P1 follows B thereafter.
For a later root, --prior-response supplies the earlier solved response and
changes P1's hand reach. This is a local nested-resolve pilot, not yet a
playable whole-game online policy.
"""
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

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.cfr69_nested_handoff import (
    P1PrefixPolicy, counterfactual_pair_weights, expand_local_response,
)
from scripts.run_cfr69_guarded_first_response import root_outside, solve_guarded


def collect_values(service: ContinuationValueService, br: BatchedLimitedBestResponse,
                   history: tuple[int, ...], chance: np.ndarray,
                   options: tuple[str, ...]) -> tuple[np.ndarray, list[int]]:
    """Transient local values [P1 action, P1 hand, P2 hand, P2 option]."""
    n, k = len(br.hands), br.k
    last = history[-1]
    actions = [-1, *range(last + 1, k)]
    values = np.zeros((len(actions), n, n, len(options)), dtype=np.float32)
    call = np.where(br.truth[last], -1.0, 1.0).astype(np.float32)
    values[0] = call[:, :, None]
    pairs = np.argwhere(chance > 0)
    key_batch = max(1, service.batch_size // service.reps)
    for action_index, a in enumerate(actions[1:], 1):
        for option_index, option in enumerate(options):
            for start in range(0, len(pairs), key_batch):
                chunk = pairs[start:start + key_batch]
                means, _ = service.evaluate_dense((*history, a), chunk[:, 0],
                                                   chunk[:, 1], option)
                values[action_index, chunk[:, 0], chunk[:, 1], option_index] = means
    return values, actions


def restricted_p2_values(values: np.ndarray, chance: np.ndarray,
                         p1_policy: np.ndarray) -> np.ndarray:
    """P2 menu best-response value for every P2 hand, including own action reach."""
    weighted = np.einsum("ha,ahbm,hb->abm", p1_policy, values, chance,
                         optimize=True)
    mass = chance.sum(axis=0)
    return -weighted.min(axis=2).sum(axis=0) / np.maximum(mass, 1e-30)


def run(args: argparse.Namespace) -> dict:
    history = tuple(args.history)
    if (len(history) < 2 or len(history) % 2 or history[-1] >= 68
            or not all(a < b for a, b in zip(history, history[1:]))):
        raise ValueError("Require even-length increasing history ending before claim 68")
    torch.set_num_threads(1)
    start = time.perf_counter()
    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    opening = np.load(args.opening)
    if opening.shape != (len(br.hands), br.k):
        raise ValueError("P22 opening has wrong shape")
    prefix = P1PrefixPolicy.from_files(args.opening, args.meta_first_response)
    saved = ([args.prior_response] if args.prior_response is not None else [])
    saved += args.resolved_prefix
    for artifact in saved:
        document = json.loads((artifact / "summary.json").read_text(encoding="utf-8"))
        root = tuple(document["root"])
        if len(root) >= len(history) or history[:len(root)] != root:
            raise ValueError(f"Saved response {artifact} is not an earlier root")
        local = np.load(artifact / "response.npy")
        if local.shape[0] != len(br.hands):
            raise ValueError("Saved response hand count differs")
        prefix.install(root, expand_local_response(
            root, document["actions"], local, br.k))
    chance, root_reach_mass = counterfactual_pair_weights(
        spec, br.hands, prefix, history)
    prior_range_tv = None
    if len(history) >= 4:
        b_prefix = P1PrefixPolicy(opening)
        for i in range(2, len(history), 2):
            earlier = history[:i]
            prior_hid = sum(1 << claim for claim in earlier)
            b_prefix.install(earlier, br._probs(prior_hid))
        b_reach_chance, _ = counterfactual_pair_weights(
            spec, br.hands, b_prefix, history)
        prior_range_tv = float(0.5 * np.abs(
            chance.sum(axis=1) - b_reach_chance.sum(axis=1)).sum())
    root_hid = sum(1 << claim for claim in history)
    action_cols = [0, *[a + 1 for a in range(history[-1] + 1, br.k)]]
    reference = np.asarray(br._probs(root_hid)[:, action_cols], dtype=np.float32)
    reference /= reference.sum(axis=1, keepdims=True)
    b = BatchedOpeningRollout(str(args.blueprint), args.device)
    j = BatchedOpeningRollout(str(args.blueprint), args.device,
                              opponent=str(args.j_policy))
    service = ContinuationValueService({"B": b, "J": j}, reps=args.reps,
                                        batch_size=args.batch_size, seed=args.seed)
    setup_seconds = time.perf_counter() - start
    start = time.perf_counter()
    values, actions = collect_values(service, br, history, chance,
                                     ("B", "J", "Call"))
    rollout_seconds = time.perf_counter() - start
    outside = root_outside(values, chance, reference)
    start = time.perf_counter()
    solved, entry, menu = solve_guarded(values, chance, reference, outside,
                                        iterations=args.iterations,
                                        device=args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    solve_seconds = time.perf_counter() - start
    active = chance.sum(axis=0) > 0
    reference_value = restricted_p2_values(values, chance, reference)
    solved_value = restricted_p2_values(values, chance, solved)
    margin = reference_value - solved_value
    heldout = {}
    if args.heldout_reps:
        hold = ContinuationValueService({"B": b, "J": j},
                                         reps=args.heldout_reps,
                                         batch_size=args.batch_size,
                                         seed=args.seed + 1_000_003)
        began = time.perf_counter()
        check_values, _ = collect_values(hold, br, history, chance,
                                         ("B", "J", "Call"))
        check_margin = (restricted_p2_values(check_values, chance, reference)
                        - restricted_p2_values(check_values, chance, solved))
        heldout = {
            "heldout_reps": args.heldout_reps,
            "heldout_seconds": time.perf_counter() - began,
            "heldout_rollout_rows": hold.rollout_rows,
            "heldout_suffix_inference_seconds": hold.inference_seconds,
            "heldout_min_p2_hand_margin": float(check_margin[active].min()),
            "heldout_negative_margin_hands": int((check_margin[active] < -1e-4).sum()),
            "heldout_weighted_p2_hand_margin": float(np.average(
                check_margin[active], weights=chance.sum(axis=0)[active])),
        }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "response.npy", solved)
    np.save(output / "reference.npy", reference)
    np.save(output / "root_entry.npy", entry)
    np.save(output / "p2_menu.npy", menu)
    summary = {
        "root": list(history), "actions": actions,
        "prior_response": str(args.prior_response) if args.prior_response else None,
        "meta_first_response": str(args.meta_first_response)
        if args.meta_first_response else None,
        "resolved_prefixes": [str(path) for path in saved],
        "p1_hand_range_tv_vs_b_reach": prior_range_tv,
        "counterfactual_root_reach_mass": root_reach_mass,
        "options": ["B", "J", "Call"],
        "continuation_cut": "after P1's response; P1=B from then on",
        "not_whole_game_evaluation": True,
        "reps": args.reps, "iterations": args.iterations,
        "valid_hand_pairs": int(np.count_nonzero(chance)),
        "local_value_shape": list(values.shape),
        "unique_rollout_queries": service.unique_rollout_queries,
        "rollout_rows": service.rollout_rows,
        "cache_hits": service.cache_hits,
        "suffix_inference_seconds": service.inference_seconds,
        "peak_cached_leaf_values": service.peak_cache_entries,
        "setup_seconds": setup_seconds, "rollout_seconds": rollout_seconds,
        "solve_seconds": solve_seconds,
        "mean_guard_entry": float(np.average(entry[active, 0],
                                             weights=chance.sum(axis=0)[active])),
        "training_menu_min_p2_hand_margin": float(margin[active].min()),
        "training_menu_negative_margin_hands": int((margin[active] < -1e-4).sum()),
        "mean_p1_hand_total_variation": float(
            np.average(0.5 * np.abs(solved-reference).sum(axis=1),
                       weights=chance.sum(axis=1))),
        **heldout,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2),
                                         encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--opening", type=Path, required=True)
    ap.add_argument("--history", type=int, nargs="+", required=True)
    ap.add_argument("--prior-response", type=Path)
    ap.add_argument("--meta-first-response", type=Path,
                    help="Saved meta-iteration response.npy, paired here with --opening")
    ap.add_argument("--resolved-prefix", type=Path, action="append", default=[],
                    help="Earlier local-response artifact; repeat as play goes deeper")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--heldout-reps", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=20261022)
    print(json.dumps(run(ap.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
