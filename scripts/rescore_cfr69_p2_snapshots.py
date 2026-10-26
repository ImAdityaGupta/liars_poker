"""Score saved P2 CFR+ snapshots against a fresh P1 depth-one responder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--meta", type=int, required=True)
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--final-games", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=None,
                        help="Use one game/deal stream across Q rounds when supplied")
    args = parser.parse_args()
    if args.meta < 1 or args.games < 2 or args.final_games < args.games:
        parser.error("Invalid meta iteration or game counts")

    tag = f"q{args.meta:02d}"
    solve = args.experiment_root / f"solve_{tag}"
    output = args.experiment_root / f"evaluation_{tag}" / "checkpoint_curve"
    output.mkdir(parents=True, exist_ok=True)
    iterations = range(200, 2001, 200)
    started = time.perf_counter()
    for iteration in iterations:
        count = args.final_games if iteration == 2000 else args.games
        seed = args.seed if args.seed is not None else 20261026 + args.meta
        snapshot = solve / f"snapshot_{iteration:05d}"
        if not (snapshot / "complete.json").exists():
            raise FileNotFoundError(snapshot / "complete.json")
        result = output / f"snapshot_{iteration:05d}"
        metrics_path = result / "metrics.json"
        request_path = result / "request.json"
        existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        request = json.loads(request_path.read_text(encoding="utf-8")) if request_path.exists() else {}
        if (existing.get("FIRST_B", {}).get("games") == count and
                request.get("seed") == seed):
            continue
        write_json(output / "progress.json", {
            "status": "running", "meta": args.meta,
            "current_cfr_iteration": iteration,
            "completed": sum((output / f"snapshot_{i:05d}" / "metrics.json").exists()
                             for i in range(200, iteration, 200)),
            "total": 10, "games": count, "seed": seed,
            "elapsed_seconds_session": time.perf_counter() - started,
        })
        command = [sys.executable, "-u", "scripts/evaluate_cfr69_p2_fresh_p1_d1.py",
                   "--blueprint", str(args.blueprint),
                   "--j-policy", str(args.j_policy),
                   "--p2-export", str(snapshot),
                   "--run-root", str(args.run_root),
                   "--output", str(result), "--policies", "FIRST_B",
                   "--games", str(count), "--batch", "2048",
                   "--seed", str(seed)]
        with (output / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"Scoring {tag} snapshot {iteration} on {count} games, seed {seed}\n")
            log.flush()
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        write_json(request_path, {"seed": seed, "games": count,
                                  "snapshot": str(snapshot), "method": "batched"})
        score = json.loads(metrics_path.read_text(encoding="utf-8"))["FIRST_B"]
        print(json.dumps({"meta": args.meta, "iteration": iteration,
                          "p2_win": 1 - score["p1_win"],
                          "games": count}), flush=True)
    write_json(output / "progress.json", {
        "status": "complete", "meta": args.meta, "completed": 10, "total": 10,
        "elapsed_seconds_session": time.perf_counter() - started,
    })


if __name__ == "__main__":
    main()
