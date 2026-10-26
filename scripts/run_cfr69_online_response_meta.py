"""One-root nested menu expansion against fresh first-only P2 responders.

This is an experimental local solve, not a certified whole-game policy. A
generated R_i chooses its first P2 continuation action by depth-one response
to candidate i's composite P1 prefix, then follows B. P1 follows B after the
resolved response. The restricted root guard is checked on independent draws.
"""
from __future__ import annotations

import argparse
from itertools import combinations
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
from scripts.cfr69_sparse_third import SparseThirdDecisionOverlay
from scripts.cfr69_nested_handoff import (
    P1PrefixPolicy, counterfactual_pair_weights, expand_local_response,
)
from scripts.run_cfr69_guarded_first_response import (
    OverlayResponder, root_outside, solve_guarded,
)
from scripts.run_cfr69_online_response_pilot import (
    collect_values, restricted_p2_values,
)


def load_prefix(args, hand_count: int) -> P1PrefixPolicy:
    prefix = P1PrefixPolicy.from_files(args.opening, args.meta_first_response)
    saved = ([args.prior_response] if args.prior_response else [])
    for artifact in saved + args.resolved_prefix:
        document = json.loads((artifact / "summary.json").read_text(encoding="utf-8"))
        root = tuple(document["root"])
        if len(root) >= len(args.history) or tuple(args.history[:len(root)]) != root:
            raise ValueError(f"Saved response {artifact} is not an earlier root")
        local = np.load(artifact / "response.npy")
        if local.shape[0] != hand_count:
            raise ValueError(f"Saved response {artifact} has wrong hand count")
        prefix.install(root, expand_local_response(
            root, document["actions"], local, prefix.k))
    return prefix


def first_only_responder_engine(blueprint: Path, device: str,
                                prefix: P1PrefixPolicy, history: tuple[int, ...],
                                actions: list[int], candidate: np.ndarray,
                                history_batch_size: int) -> BatchedOpeningRollout:
    """Freeze a depth-one P2 decision against this P1 prefix at each leaf."""
    policy, _ = load_policy(str(blueprint))
    policy.device = torch.device(device)
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    rows = {}
    for length in range(2, len(history), 2):
        prior = history[:length]
        rows[sum(1 << claim for claim in prior)] = prefix.rows(prior)
    current_hid = sum(1 << claim for claim in history)
    rows[current_hid] = expand_local_response(history, actions, candidate, prefix.k)
    responder = OverlayResponder(policy, prefix.opening, rows, cache_size=300_000)
    np.testing.assert_allclose(responder._probs(current_hid), rows[current_hid],
                               atol=1e-6)
    engine = BatchedOpeningRollout(str(blueprint), device)
    engine.responder = responder
    engine.responder_first_only = True
    engine.batch_responder = True
    engine.responder_history_batch_size = history_batch_size
    return engine


def full_d1_reference_engine(blueprint: Path, device: str,
                             prefix: P1PrefixPolicy,
                             third: SparseThirdDecisionOverlay | None,
                             history_batch_size: int) -> BatchedOpeningRollout:
    """Freeze a full D1 P2 response to the current complete P1 composite."""
    policy, _ = load_policy(str(blueprint))
    policy.device = torch.device(device)
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    rows = {}
    if prefix.first_response is not None:
        rows.update({(1 << c) | (1 << r): prefix.first_response[i]
                     for i, (c, r) in enumerate(combinations(range(prefix.k), 2))})
    rows.update({sum(1 << claim for claim in root): response
                 for root, response in prefix.resolved.items()})
    if third is not None:
        rows.update(third.as_responder_rows())
    engine = BatchedOpeningRollout(str(blueprint), device)
    engine.responder = OverlayResponder(policy, prefix.opening, rows,
                                        cache_size=300_000)
    engine.batch_responder = True
    engine.responder_history_batch_size = history_batch_size
    engine.p1_third_overlay = third
    return engine


def guard_scores(values: np.ndarray, chance: np.ndarray,
                 reference: np.ndarray, candidates: list[np.ndarray],
                 tolerance: float) -> tuple[int, list[dict]]:
    """Pick a validated candidate against one common expanded menu, or B."""
    mass = chance.sum(axis=0)
    active = mass > 0
    ref_p2 = restricted_p2_values(values, chance, reference)
    rows = []
    best_index, best_score = 0, -float(np.dot(mass, ref_p2))
    for index, candidate in enumerate(candidates, 1):
        p2 = restricted_p2_values(values, chance, candidate)
        margin = ref_p2 - p2
        score = -float(np.dot(mass, p2))
        eligible = bool(margin[active].min() >= -tolerance)
        rows.append({"candidate": index, "min_p2_hand_guard_margin":
                     float(margin[active].min()), "weighted_p1_restricted_value": score,
                     "eligible": eligible})
        if eligible and score > best_score:
            best_index, best_score = index, score
    return best_index, rows


def run(args: argparse.Namespace) -> dict:
    history = tuple(args.history)
    if (len(history) < 2 or len(history) % 2 or history[-1] >= 68
            or any(a >= b for a, b in zip(history, history[1:]))):
        raise ValueError("Expected even-length increasing P1 response root")
    if (args.meta_iterations < 1 or args.reps < 2 or args.heldout_reps < 2
            or args.audit_reps < 2 or args.guard_tolerance < 0):
        raise ValueError("Need positive iterations, at least two draws per stream, and nonnegative tolerance")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite local meta run: {args.output}")
    torch.set_num_threads(1)
    began = time.perf_counter()
    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    prefix = load_prefix(args, len(br.hands))
    chance, root_reach = counterfactual_pair_weights(spec, br.hands, prefix, history)
    third = (SparseThirdDecisionOverlay.load(args.sparse_snapshot,
                                            claim_count=br.k,
                                            hand_count=len(br.hands),
                                            device=args.device)
             if args.sparse_snapshot else None)
    actions = [-1, *range(history[-1] + 1, br.k)]
    cols = [0, *[a + 1 for a in actions[1:]]]
    reference = np.asarray(br._probs(sum(1 << c for c in history))[:, cols],
                           dtype=np.float32)
    if third is not None:
        for saved_root, saved_rows in zip(third.roots, third.rows):
            if tuple(int(c) for c in saved_root) == history:
                reference = np.asarray(saved_rows[:, cols], dtype=np.float32)
                break
    reference /= reference.sum(axis=1, keepdims=True)

    b = BatchedOpeningRollout(str(args.blueprint), args.device)
    j = BatchedOpeningRollout(str(args.blueprint), args.device,
                              opponent=str(args.j_policy))
    engines = {"B": b, "J": j}
    if args.initial_d1:
        engines["R0"] = full_d1_reference_engine(
            args.blueprint, args.device, prefix, third,
            args.history_batch_size)
    train = ContinuationValueService(engines, reps=args.reps,
                                     batch_size=args.batch_size, seed=args.seed)
    heldout = ContinuationValueService(engines, reps=args.heldout_reps,
                                       batch_size=args.batch_size,
                                       seed=args.seed + 1_000_003)
    initial_menu = ("B", "J", "Call", "R0") if args.initial_d1 else (
        "B", "J", "Call")
    train_values, _ = collect_values(train, br, history, chance, initial_menu)
    heldout_values, _ = collect_values(heldout, br, history, chance,
                                       initial_menu)
    menu = list(initial_menu)
    candidates = []
    args.output.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.meta_iterations + 1):
        started = time.perf_counter()
        outside = root_outside(train_values, chance, reference)
        candidate, entry, p2_menu = solve_guarded(
            train_values, chance, reference, outside,
            iterations=args.cfr_iterations, device=args.device)
        candidates.append(candidate)
        np.save(args.output / f"candidate_P{iteration:02d}.npy", candidate)
        np.save(args.output / f"root_entry_P{iteration:02d}.npy", entry)
        np.save(args.output / f"p2_menu_P{iteration:02d}.npy", p2_menu)
        _, current_check = guard_scores(heldout_values, chance, reference,
                                        [candidate], args.guard_tolerance)
        record = {"iteration": iteration, "menu": menu.copy(),
                  "training_min_p2_hand_guard_margin": float((
                      restricted_p2_values(train_values, chance, reference)
                      - restricted_p2_values(train_values, chance, candidate))[
                          chance.sum(axis=0) > 0].min()),
                  "heldout": current_check[0],
                  "seconds_through_solve": time.perf_counter() - started}

        # R_i attacks the candidate just produced. Its source rows are saved
        # above, so the menu column can be reconstructed later.
        name = f"R{iteration}"
        responder_engine = first_only_responder_engine(
            args.blueprint, args.device, prefix, history, actions, candidate,
            args.history_batch_size)
        train.engines[name] = responder_engine
        heldout.engines[name] = responder_engine
        new_values, _ = collect_values(train, br, history, chance, (name,))
        new_heldout, _ = collect_values(heldout, br, history, chance, (name,))
        train_values = np.concatenate((train_values, new_values), axis=3)
        heldout_values = np.concatenate((heldout_values, new_heldout), axis=3)
        menu.append(name)
        record["new_responder"] = name
        record["seconds_full_iteration"] = time.perf_counter() - started
        record["training_rollout_rows_cumulative"] = train.rollout_rows
        with (args.output / "progress.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    selected, validation = guard_scores(heldout_values, chance, reference,
                                        candidates, args.guard_tolerance)
    selected_policy = reference if selected == 0 else candidates[selected - 1]
    if selected == 0:
        # The reference compared with itself has exactly zero guard margin.
        # Recomputing every leaf on a third stream cannot change this result.
        audit_passed = True
        audited = [{"candidate": 0, "eligible": True,
                    "skipped": "reference_selected"}]
        audit_rollout_rows = 0
    else:
        # Independently audit only a policy that would change play.
        audit = ContinuationValueService(train.engines, reps=args.audit_reps,
                                         batch_size=args.batch_size,
                                         seed=args.seed + 2_000_003)
        audit_values, _ = collect_values(audit, br, history, chance, tuple(menu))
        _, audited = guard_scores(audit_values, chance, reference,
                                  [selected_policy], args.guard_tolerance)
        audit_passed = bool(audited[0]["eligible"])
        audit_rollout_rows = audit.rollout_rows
    deployed = selected if audit_passed else 0
    np.save(args.output / "response.npy",
            selected_policy if audit_passed else reference)
    summary = {"root": list(history), "actions": actions,
               "opening": str(args.opening),
               "meta_first_response": str(args.meta_first_response)
               if args.meta_first_response else None,
               "prior_response": str(args.prior_response)
               if args.prior_response else None,
               "resolved_prefixes": [str(x) for x in args.resolved_prefix],
               "reference": ("saved sparse response at this root"
                             if third is not None and any(
                                 tuple(int(c) for c in row) == history
                                 for row in third.roots)
                             else "B at this root") +
                            "; B after the next P1 claim",
               "initial_full_d1": args.initial_d1,
               "sparse_snapshot": str(args.sparse_snapshot)
               if args.sparse_snapshot else None,
               "generated_responder": "first P2 continuation decision depth-one; then B",
               "menu": menu, "root_reach_mass": root_reach,
               "candidate_count": len(candidates), "validation": validation,
               "selected_candidate": selected, "audit": audited[0],
               "audit_passed": audit_passed, "saved_response_candidate": deployed,
               "not_whole_game_safety_certificate": True,
               "train_rollout_rows": train.rollout_rows,
               "heldout_rollout_rows": heldout.rollout_rows,
               "audit_rollout_rows": audit_rollout_rows,
               "elapsed_seconds": time.perf_counter() - began}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2),
                                                 encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--opening", type=Path, required=True)
    ap.add_argument("--history", type=int, nargs="+", required=True)
    ap.add_argument("--meta-first-response", type=Path)
    ap.add_argument("--sparse-snapshot", type=Path)
    ap.add_argument("--initial-d1", action="store_true")
    ap.add_argument("--prior-response", type=Path)
    ap.add_argument("--resolved-prefix", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--meta-iterations", type=int, default=2)
    ap.add_argument("--cfr-iterations", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--heldout-reps", type=int, default=64)
    ap.add_argument("--audit-reps", type=int, default=64)
    ap.add_argument("--guard-tolerance", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=32768)
    ap.add_argument("--history-batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261022)
    print(json.dumps(run(ap.parse_args()), indent=2), flush=True)


if __name__ == "__main__":
    main()
