"""Resumeable M08 sparse-suffix discovery, local meta solves, and evaluation.

The early M08 tables remain frozen for every iteration of this runner. Each
iteration discovers roots from complete games, solves a bounded batch of roots
against a menu containing a fresh full D1 policy, and evaluates the frozen
composite. The root limit is a compute budget; the discovery file retains every
encountered public root for later iterations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_cfr69_sparse_third_snapshot import build


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def run_checked(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as output:
        output.write("COMMAND " + " ".join(command) + "\n")
        output.flush()
        subprocess.run(command, cwd=ROOT, stdout=output,
                       stderr=subprocess.STDOUT, check=True)


def source_artifacts(sparse: Path) -> dict[tuple[int, ...], Path]:
    metadata = json.loads((sparse / "metadata.json").read_text(encoding="utf-8"))
    return {tuple(item["root"]): Path(item["artifact"])
            for item in metadata["sources"]}


def root_priority(discovery: dict, known: set[tuple[int, ...]],
                  attempted: set[tuple[int, ...]], limit: int,
                  refresh: int) -> list[tuple[int, ...]]:
    mass: dict[tuple[int, ...], float] = {}
    for result in discovery["results"].values():
        for item in result["roots"]:
            root = tuple(int(c) for c in item["history"])
            if root[-1] >= 68:  # P1 can only call the final claim.
                continue
            mass[root] = mass.get(root, 0.0) + float(item["mass"])
    ordered = sorted(mass, key=lambda root: (-mass[root], root))
    selected = [root for root in ordered if root not in known
                and root not in attempted][:limit]
    selected += [root for root in ordered if root in known][:refresh]
    return list(dict.fromkeys(selected))


def root_artifact(stage: Path, root_tag: str) -> Path:
    """Resume a completed root or use a new directory after an interrupted one."""
    for retry in range(100):
        suffix = "" if retry == 0 else f"_retry{retry:02d}"
        candidate = stage / f"root_{root_tag}{suffix}"
        if (candidate / "summary.json").exists():
            return candidate
        if not candidate.exists() or not any(candidate.iterdir()):
            return candidate
    raise RuntimeError(f"Too many incomplete attempts for root {root_tag}")


def run(args) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    if args.start_sparse is None:
        current = args.output / "base_sparse"
        if not (current / "metadata.json").exists():
            build(args.snapshot, [], current)
    else:
        current = args.start_sparse
    known = source_artifacts(current)
    state_path = args.output / "progress.json"
    state = (json.loads(state_path.read_text(encoding="utf-8"))
             if state_path.exists() else {"iterations": [], "attempted": []})
    attempted = {tuple(root) for root in state["attempted"]}
    for number in range(1, args.meta_iterations + 1):
        tag = f"m{number:02d}"
        stage = args.output / tag
        stage.mkdir(parents=True, exist_ok=True)
        frozen = stage / "sparse_snapshot"
        completed = any(item["iteration"] == number
                        for item in state["iterations"])
        if (completed and (frozen / "metadata.json").exists() and
                (not args.evaluate or
                 (stage / "evaluation" / "metrics.json").exists())):
            current = frozen
            known = source_artifacts(current)
            continue
        discovery_path = stage / "discovery.json"
        if not discovery_path.exists():
            command = [sys.executable, "-u",
                       "scripts/discover_cfr69_third_roots.py",
                       "--blueprint", str(args.blueprint),
                       "--j-policy", str(args.j_policy),
                       "--snapshot", str(args.snapshot),
                       "--sparse-snapshot", str(current),
                       "--output", str(discovery_path),
                       "--opponents", *args.opponents,
                       "--games", str(args.discovery_games),
                       "--batch", str(args.batch),
                       "--device", args.device,
                       "--seed", str(args.seed + number)]
            run_checked(command, stage / "discovery.log")
        discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
        selection_path = stage / "selection.json"
        if selection_path.exists():
            selected = [tuple(root) for root in json.loads(
                selection_path.read_text(encoding="utf-8"))["roots"]]
        else:
            selected = root_priority(discovery, set(known), attempted,
                                     args.roots_per_iteration,
                                     args.refresh_covered)
            save_json(selection_path, {"roots": [list(root) for root in selected]})
        record = {"iteration": number, "input_sparse": str(current),
                  "selected_roots": [list(root) for root in selected],
                  "accepted": [], "rejected": [],
                  "settings": {
                      "discovery_games": args.discovery_games,
                      "opponents": list(args.opponents),
                      "roots_per_iteration": args.roots_per_iteration,
                      "local_meta_iterations": args.local_meta_iterations,
                      "initial_d1": args.initial_d1,
                      "reps": args.reps,
                      "heldout_reps": args.heldout_reps,
                      "audit_reps": args.audit_reps,
                      "cfr_iterations": args.cfr_iterations,
                      "guard_tolerance": args.guard_tolerance,
                      "eval_games": args.eval_games if args.evaluate else 0,
                      "d1_replicates": (args.d1_replicates if args.evaluate
                                        and not args.skip_eval_d1 else 0)}}
        for root in selected:
            root_tag = "_".join(str(c) for c in root)
            artifact = root_artifact(stage, root_tag)
            summary_path = artifact / "summary.json"
            if not summary_path.exists():
                command = [sys.executable, "-u",
                           "scripts/run_cfr69_online_response_meta.py",
                           "--blueprint", str(args.blueprint),
                           "--j-policy", str(args.j_policy),
                           "--opening", str(args.snapshot / "opening.npy"),
                           "--meta-first-response", str(args.snapshot),
                           "--sparse-snapshot", str(current),
                           "--history", *(str(c) for c in root),
                           "--output", str(artifact),
                           "--device", args.device,
                           "--meta-iterations", str(args.local_meta_iterations),
                           "--cfr-iterations", str(args.cfr_iterations),
                           "--reps", str(args.reps),
                           "--heldout-reps", str(args.heldout_reps),
                           "--audit-reps", str(args.audit_reps),
                           "--guard-tolerance", str(args.guard_tolerance),
                           "--batch-size", str(args.value_batch),
                           "--seed", str(args.seed + number)]
                if args.initial_d1:
                    command.append("--initial-d1")
                run_checked(command, stage / f"root_{root_tag}.log")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            attempted.add(root)
            if summary["saved_response_candidate"]:
                known[root] = artifact
                record["accepted"].append(list(root))
            else:
                record["rejected"].append(list(root))
            state["attempted"] = [list(item) for item in sorted(attempted)]
            save_json(state_path, state)
        if not (frozen / "metadata.json").exists():
            build(args.snapshot, [known[root] for root in sorted(known)], frozen)
        current = frozen
        if args.evaluate and not (stage / "evaluation" / "metrics.json").exists():
            command = [sys.executable, "-u",
                       "scripts/evaluate_cfr69_sparse_third.py",
                       "--blueprint", str(args.blueprint),
                       "--j-policy", str(args.j_policy),
                       "--snapshot", str(args.snapshot),
                       "--sparse-snapshot", str(current),
                       "--output", str(stage / "evaluation"),
                       "--device", args.device,
                       "--games", str(args.eval_games),
                       "--batch", str(args.batch),
                       "--d1-replicates", str(args.d1_replicates),
                       "--d1-games", str(args.d1_games),
                       "--seed", str(args.seed + number)]
            if args.skip_eval_d1:
                command.append("--skip-d1")
            run_checked(command, stage / "evaluation.log")
        record["frozen_sparse"] = str(current)
        state["iterations"] = [item for item in state["iterations"]
                               if item["iteration"] != number] + [record]
        state["attempted"] = [list(item) for item in sorted(attempted)]
        save_json(state_path, state)
        print(json.dumps(record), flush=True)
        known = source_artifacts(current)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--start-sparse", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--opponents", nargs="+", choices=("B", "J", "D1"),
                        default=("B", "J", "D1"))
    parser.add_argument("--meta-iterations", type=int, default=2)
    parser.add_argument("--roots-per-iteration", type=int, default=5)
    parser.add_argument("--refresh-covered", type=int, default=0)
    parser.add_argument("--discovery-games", type=int, default=8192)
    parser.add_argument("--local-meta-iterations", type=int, default=2)
    parser.add_argument("--initial-d1", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--heldout-reps", type=int, default=16)
    parser.add_argument("--audit-reps", type=int, default=16)
    parser.add_argument("--cfr-iterations", type=int, default=500)
    parser.add_argument("--guard-tolerance", type=float, default=0.002)
    parser.add_argument("--value-batch", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--eval-games", type=int, default=131072)
    parser.add_argument("--d1-replicates", type=int, default=8)
    parser.add_argument("--d1-games", type=int, default=8192)
    parser.add_argument("--skip-eval-d1", action="store_true")
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if min(args.meta_iterations, args.roots_per_iteration,
           args.discovery_games, args.local_meta_iterations, args.reps,
           args.heldout_reps, args.audit_reps, args.cfr_iterations,
           args.value_batch, args.batch) < 1 or args.refresh_covered < 0:
        parser.error("Iteration, game, rollout, and batch counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
