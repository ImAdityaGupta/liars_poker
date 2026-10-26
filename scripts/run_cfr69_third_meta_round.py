"""One global-responder menu expansion over 500 new third-decision roots.

M08's first two P1 decisions and B after the third decision stay fixed. A
full-game D1 responder to each previous complete composite is a frozen P2
menu option. This round improves the third-decision rows only, then saves a
complete sparse overlay. Each root uses an independent held-out guard check.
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
from scripts.build_cfr69_sparse_third_snapshot import build, normalize_saved_rows
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.cfr69_sparse_third import SparseThirdDecisionOverlay
from scripts.run_cfr69_guarded_first_response import root_outside, solve_guarded
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine, guard_scores
from scripts.run_cfr69_online_response_pilot import collect_values


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def source_artifacts(snapshot: Path) -> dict[tuple[int, ...], Path]:
    metadata = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
    return {tuple(item["root"]): Path(item["artifact"])
            for item in metadata["sources"]}


def select_roots(discoveries: list[dict], known: set[tuple[int, ...]],
                 attempted: set[tuple[int, ...]], new_count: int,
                 refresh_count: int) -> tuple[list[tuple[int, ...]],
                                              list[tuple[int, ...]], dict]:
    mass: dict[tuple[int, ...], float] = {}
    per_opponent: dict[str, dict[tuple[int, ...], float]] = {}
    for discovery in discoveries:
        for name, result in discovery["results"].items():
            per_opponent.setdefault(name, {})
            for item in result["roots"]:
                root = tuple(int(c) for c in item["history"])
                if root[-1] >= 68:
                    continue
                value = float(item["mass"])
                per_opponent[name][root] = per_opponent[name].get(root, 0.0) + value
                mass[root] = mass.get(root, 0.0) + value
    ordered = sorted(mass, key=lambda root: (-mass[root], root))
    new = [root for root in ordered if root not in known and root not in attempted]
    if len(new) < new_count:
        raise ValueError(f"Only {len(new)} unseen roots; need {new_count}")
    selected_new = new[:new_count]
    refresh = [root for root in ordered if root in known]
    # The full set of existing responses is revisited by default. Roots absent
    # from this discovery still retain their existing saved rows.
    if refresh_count < 0:
        refresh.extend(sorted(known - set(refresh)))
    else:
        refresh = refresh[:refresh_count]
    return selected_new, refresh, {name: len(roots)
                                   for name, roots in per_opponent.items()}


def reference_rows(root: tuple[int, ...], br, overlay,
                   actions: list[int]) -> np.ndarray:
    columns = [0, *[claim + 1 for claim in actions[1:]]]
    index = {tuple(int(c) for c in row): i
             for i, row in enumerate(overlay.roots)}.get(root)
    if index is None:
        rows = np.asarray(br._probs(sum(1 << c for c in root))[:, columns],
                          dtype=np.float32)
    else:
        rows = overlay.rows[index][:, columns].copy()
    rows /= rows.sum(axis=1, keepdims=True)
    return rows


def next_artifact(stage: Path, root: tuple[int, ...]) -> Path:
    tag = "_".join(map(str, root))
    for retry in range(100):
        path = stage / "roots" / (tag if retry == 0 else f"{tag}_retry{retry:02d}")
        if not path.exists() or not any(path.iterdir()):
            return path
    raise RuntimeError(f"Too many incomplete attempts for {root}")


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "status.json"
    initial = source_artifacts(args.start_sparse)
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status["start_sparse"] != str(args.start_sparse):
            raise ValueError("Resume source snapshot differs")
        if status["responder_sources"] != [str(path) for path in args.response_source]:
            raise ValueError("Resume responder menu differs")
        if len(status["new_roots"]) != args.new_roots:
            raise ValueError("Resume new-root budget differs")
        status.pop("error", None)
    else:
        discoveries = [json.loads(path.read_text(encoding="utf-8"))
                       for path in args.discovery]
        attempted = set()
        for path in args.exclude_status:
            previous = json.loads(path.read_text(encoding="utf-8"))
            attempted.update(tuple(item["root"]) for item in previous["roots"])
        new, refresh, counts = select_roots(discoveries, set(initial), attempted,
                                            args.new_roots, args.refresh_roots)
        status = {"state": "starting", "start_sparse": str(args.start_sparse),
                  "new_roots": [list(root) for root in new],
                  "refreshed_roots": [list(root) for root in refresh],
                  "discovery_unique": counts, "roots": [],
                  "menu": ["B", "J", "Call", "R7", *
                           [f"R{i:02d}" for i in range(len(args.response_source))]],
                  "responder_sources": [str(path) for path in args.response_source],
                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        save_json(status_path, status)
    known = initial.copy()
    for record in status["roots"]:
        if record["accepted"]:
            known[tuple(record["root"])] = Path(record["artifact"])
    completed = {tuple(record["root"]) for record in status["roots"]}
    roots = ([tuple(root) for root in status["new_roots"]] +
             [tuple(root) for root in status["refreshed_roots"]])
    if len(status["new_roots"]) != args.new_roots:
        raise AssertionError("Stage did not select the required new roots")

    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy", args.snapshot)
    overlay = SparseThirdDecisionOverlay.load(args.start_sparse,
                                               claim_count=br.k,
                                               hand_count=len(br.hands),
                                               device=args.device)
    engines = {
        "B": BatchedOpeningRollout(str(args.blueprint), args.device),
        "J": BatchedOpeningRollout(str(args.blueprint), args.device,
                                   opponent=str(args.j_policy)),
        "R7": full_d1_reference_engine(args.blueprint, args.device,
                                       P1PrefixPolicy.from_files(
                                           args.r7_snapshot / "opening.npy",
                                           args.r7_snapshot), None,
                                       args.history_batch_size),
    }
    for i, source in enumerate(args.response_source):
        third = SparseThirdDecisionOverlay.load(source, claim_count=br.k,
                                                 hand_count=len(br.hands),
                                                 device=args.device)
        engines[f"R{i:02d}"] = full_d1_reference_engine(
            args.blueprint, args.device, prefix, third, args.history_batch_size)
    menu = status["menu"]
    responder_names = [name for name in menu if name.startswith("R")]
    started = time.perf_counter()

    def refresh(phase: str, root=None) -> None:
        status["state"] = phase
        status["processed"] = len(status["roots"])
        status["accepted"] = sum(item["accepted"] for item in status["roots"])
        status["remaining"] = len(roots) - status["processed"]
        status["saved_roots"] = len(known)
        status["elapsed_seconds_session"] = time.perf_counter() - started
        status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if root is not None:
            status["current_root"] = list(root)
        save_json(status_path, status)
        print(json.dumps({"state": phase, "processed": status["processed"],
                          "total": len(roots), "saved_roots": len(known),
                          "current_root": status.get("current_root")}), flush=True)

    def checkpoint(tag: str) -> Path:
        destination = args.output / "snapshots" / tag
        if not (destination / "metadata.json").exists():
            build(args.snapshot, [known[root] for root in sorted(known)], destination)
        status["latest_snapshot"] = str(destination)
        refresh("running")
        return destination

    refresh("running")
    for root in roots:
        if root in completed:
            continue
        artifact = next_artifact(args.output, root)
        artifact.mkdir(parents=True, exist_ok=True)
        began = time.perf_counter()
        refresh("valuing_root", root)
        try:
            chance, reach = counterfactual_pair_weights(spec, br.hands,
                                                         prefix, root)
            actions = [-1, *range(root[-1] + 1, br.k)]
            reference = reference_rows(root, br, overlay, actions)
            prepared = {}
            for name in responder_names:
                prepared[name] = engines[name].prepare_first_responder_choices(root)
            tables = []
            stream_metrics = {}
            root_seed = args.seed + sum((i + 1) * c * 1009
                                        for i, c in enumerate(root))
            for stream, reps, offset in (("train", args.reps, 0),
                                         ("heldout", args.heldout_reps, 1_000_003)):
                service = ContinuationValueService(
                    engines, reps=reps, batch_size=args.value_batch,
                    seed=root_seed + offset)
                columns = []
                times = {}
                for option in menu:
                    t0 = time.perf_counter()
                    column, observed = collect_values(service, br, root, chance,
                                                      (option,))
                    if observed != actions:
                        raise AssertionError("Action order changed")
                    columns.append(column)
                    times[option] = time.perf_counter() - t0
                tables.append(np.concatenate(columns, axis=3))
                stream_metrics[stream] = {"seconds_by_option": times,
                                          "rollout_rows": service.rollout_rows}
            train, heldout = tables
            outside = root_outside(train, chance, reference)
            t0 = time.perf_counter()
            candidate, _, _ = solve_guarded(
                train, chance, reference, outside,
                iterations=args.cfr_iterations, device=args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            solve_seconds = time.perf_counter() - t0
            candidate, candidate_mass_drift = normalize_saved_rows(
                candidate, artifact)
            selected, checks = guard_scores(heldout, chance, reference,
                                             [candidate], args.guard_tolerance)
            accepted = selected == 1
            np.save(artifact / "candidate.npy", candidate)
            if accepted:
                np.save(artifact / "response.npy", candidate)
            summary = {"root": list(root), "actions": actions,
                       "saved_response_candidate": int(accepted),
                       "audit_passed": None, "validation": checks[0],
                       "menu": menu, "reference_snapshot": str(args.start_sparse),
                       "p1_after_cut": "B", "sampled_guard_only": True,
                       "candidate_row_mass_drift": candidate_mass_drift}
            save_json(artifact / "summary.json", summary)
            if accepted:
                known[root] = artifact
            status["roots"].append({"root": list(root), "artifact": str(artifact),
                                    "new": root not in initial,
                                    "accepted": accepted,
                                    "root_counterfactual_reach": reach,
                                    "seconds": time.perf_counter() - began,
                                    "prepared_seconds": prepared,
                                    "solve_seconds": solve_seconds,
                                    "streams": stream_metrics,
                                    "heldout": checks[0]})
            completed.add(root)
            for name in responder_names:
                engines[name].clear_first_responder_choices()
                engines[name].later_choices.clear()
            refresh("running")
            if len(status["roots"]) % args.snapshot_every == 0:
                checkpoint(f"processed_{len(status['roots']):05d}")
        except Exception as error:
            status["error"] = f"{type(error).__name__}: {error}"
            refresh("error", root)
            raise
    final = checkpoint("final")
    status["final_snapshot"] = str(final)
    refresh("complete")
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--r7-snapshot", type=Path, required=True)
    ap.add_argument("--start-sparse", type=Path, required=True)
    ap.add_argument("--response-source", type=Path, action="append", required=True)
    ap.add_argument("--discovery", type=Path, action="append", required=True)
    ap.add_argument("--exclude-status", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--new-roots", type=int, default=500)
    ap.add_argument("--refresh-roots", type=int, default=-1)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--heldout-reps", type=int, default=8)
    ap.add_argument("--cfr-iterations", type=int, default=500)
    ap.add_argument("--guard-tolerance", type=float, default=.002)
    ap.add_argument("--value-batch", type=int, default=32768)
    ap.add_argument("--history-batch-size", type=int, default=32)
    ap.add_argument("--snapshot-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if (min(args.new_roots, args.reps, args.heldout_reps,
            args.cfr_iterations, args.value_batch, args.snapshot_every) < 1
            or args.guard_tolerance < 0):
        ap.error("Expected positive budgets and nonnegative guard tolerance")
    run(args)


if __name__ == "__main__":
    main()
