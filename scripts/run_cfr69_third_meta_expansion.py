"""Resumeable M08 third-decision meta expansion with 500 new roots per round."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def checked(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as output:
        output.write("COMMAND " + " ".join(command) + "\n")
        output.flush()
        env = os.environ.copy()
        env["PYTHON"] = sys.executable
        subprocess.run(command, cwd=ROOT, env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True)


def run(args: argparse.Namespace) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "progress.json"
    state = (json.loads(state_path.read_text(encoding="utf-8"))
             if state_path.exists() else {"state": "starting", "rounds": [],
                                           "start_sparse": str(args.start_sparse),
                                           "meta_iterations": args.meta_iterations,
                                           "new_roots_per_round": args.new_roots})
    if state["start_sparse"] != str(args.start_sparse):
        raise ValueError("Cannot resume with a different starting policy")
    if state.get("new_roots_per_round") != args.new_roots:
        first_final = args.output / "m01" / "solve" / "snapshots" / "final" / "metadata.json"
        if not first_final.exists():
            raise ValueError("Cannot change new-root budget before round 1 is finalized")
        state.setdefault("initial_new_roots_per_round",
                         state["new_roots_per_round"])
        state["new_roots_per_round"] = args.new_roots
    state["refresh_roots_per_round"] = args.refresh_roots

    def update(phase: str, number: int) -> None:
        state.update({"state": phase, "current_round": number,
                      "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                   time.gmtime())})
        save_json(state_path, state)
        print(json.dumps({"phase": phase, "round": number}), flush=True)

    current = args.start_sparse
    sources = [args.start_sparse]
    excludes = [args.initial_status]
    for number in range(1, args.meta_iterations + 1):
        stage = args.output / f"m{number:02d}"
        fixed = stage / "discovery_fixed.json"
        d1 = stage / "discovery_d1.json"
        common = ["--blueprint", str(args.blueprint),
                  "--j-policy", str(args.j_policy),
                  "--snapshot", str(args.snapshot),
                  "--sparse-snapshot", str(current),
                  "--device", args.device]
        if not fixed.exists():
            update("discovering_fixed", number)
            checked([sys.executable, "-u", "scripts/discover_cfr69_third_roots.py",
                     *common, "--output", str(fixed), "--opponents", "B", "J",
                     "--games", str(args.fixed_discovery_games), "--batch", "4096",
                     "--seed", str(args.seed + number)],
                    stage / "discovery_fixed.log")
        if not d1.exists():
            update("discovering_d1", number)
            checked([sys.executable, "-u", "scripts/discover_cfr69_third_roots.py",
                     *common, "--output", str(d1), "--opponents", "D1",
                     "--games", str(args.d1_discovery_games), "--batch", "2048",
                     "--seed", str(args.seed + number)],
                    stage / "discovery_d1.log")
        round_output = stage / "solve"
        final = round_output / "snapshots" / "final"
        if not (final / "metadata.json").exists():
            update("solving_roots", number)
            command = [sys.executable, "-u", "scripts/run_cfr69_third_meta_round.py",
                       "--blueprint", str(args.blueprint),
                       "--j-policy", str(args.j_policy),
                       "--snapshot", str(args.snapshot),
                       "--r7-snapshot", str(args.r7_snapshot),
                       "--start-sparse", str(current),
                       "--discovery", str(fixed), "--discovery", str(d1),
                       "--output", str(round_output),
                       "--device", args.device,
                       "--new-roots", str(args.new_roots),
                       "--refresh-roots", str(args.refresh_roots),
                       "--reps", str(args.reps),
                       "--heldout-reps", str(args.heldout_reps),
                       "--cfr-iterations", str(args.cfr_iterations),
                       "--guard-tolerance", str(args.guard_tolerance),
                       "--value-batch", str(args.value_batch),
                       "--snapshot-every", str(args.snapshot_every),
                       "--seed", str(args.seed + number)]
            for source in sources:
                command += ["--response-source", str(source)]
            for excluded in excludes:
                command += ["--exclude-status", str(excluded)]
            checked(command, stage / "solve.log")
        evaluation = stage / "evaluation" / "metrics.json"
        if not evaluation.exists():
            update("evaluating", number)
            checked([sys.executable, "-u", "scripts/evaluate_cfr69_sparse_third.py",
                     "--blueprint", str(args.blueprint),
                     "--j-policy", str(args.j_policy),
                     "--snapshot", str(args.snapshot),
                     "--sparse-snapshot", str(final),
                     "--output", str(stage / "evaluation"),
                     "--device", args.device,
                     "--games", str(args.eval_games),
                     "--batch", "4096",
                     "--d1-replicates", str(args.d1_replicates),
                     "--d1-games", str(args.d1_games),
                     "--seed", str(args.seed + number)],
                    stage / "evaluation.log")
        score = json.loads(evaluation.read_text(encoding="utf-8"))
        solve_status = json.loads((round_output / "status.json").read_text(
            encoding="utf-8"))
        record = {"round": number, "snapshot": str(final),
                  "processed": solve_status["processed"],
                  "new_roots": len(solve_status["new_roots"]),
                  "skipped_saved_refreshes":
                  solve_status.get("skipped_saved_refreshes", 0),
                  "accepted": solve_status["accepted"],
                  "saved_roots": solve_status["saved_roots"],
                  "fixed": score.get("fixed"),
                  "fresh_d1": score.get("sparse_fresh_d1")}
        state["rounds"] = [item for item in state["rounds"]
                           if item["round"] != number] + [record]
        state["latest_snapshot"] = str(final)
        update("round_complete", number)
        current = final
        sources.append(final)
        excludes.append(round_output / "status.json")
    update("complete", args.meta_iterations)
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--r7-snapshot", type=Path, required=True)
    ap.add_argument("--start-sparse", type=Path, required=True)
    ap.add_argument("--initial-status", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--meta-iterations", type=int, default=4)
    ap.add_argument("--new-roots", type=int, default=500)
    ap.add_argument("--refresh-roots", type=int, default=-1)
    ap.add_argument("--fixed-discovery-games", type=int, default=65536)
    ap.add_argument("--d1-discovery-games", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--heldout-reps", type=int, default=8)
    ap.add_argument("--cfr-iterations", type=int, default=500)
    ap.add_argument("--guard-tolerance", type=float, default=.002)
    ap.add_argument("--value-batch", type=int, default=32768)
    ap.add_argument("--snapshot-every", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=131072)
    ap.add_argument("--d1-replicates", type=int, default=8)
    ap.add_argument("--d1-games", type=int, default=8192)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--seed", type=int, default=20261022)
    args = ap.parse_args()
    if min(args.meta_iterations, args.new_roots, args.reps,
           args.heldout_reps, args.cfr_iterations, args.value_batch) < 1:
        ap.error("Expected positive solve budgets")
    run(args)


if __name__ == "__main__":
    main()
