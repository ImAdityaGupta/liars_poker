"""Evaluate the final frozen fixed-menu suffix against fresh whole-game D1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--games", type=int, default=131072)
    parser.add_argument("--d1-replicates", type=int, default=8)
    parser.add_argument("--d1-games", type=int, default=8192)
    args = parser.parse_args()
    status_path = args.run / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if not status.get("latest_snapshot"):
        raise ValueError("No accepted suffix snapshot to evaluate")
    output = args.run / "final_evaluation"
    command = [sys.executable, "-u",
               "scripts/evaluate_cfr69_sparse_third.py",
               "--blueprint", str(args.blueprint),
               "--j-policy", str(args.j_policy),
               "--snapshot", str(args.snapshot),
               "--sparse-snapshot", status["latest_snapshot"],
               "--output", str(output), "--games", str(args.games),
               "--d1-replicates", str(args.d1_replicates),
               "--d1-games", str(args.d1_games)]
    status["status"] = "final_fresh_d1_evaluation"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    subprocess.run(command, cwd=ROOT, check=True)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["final_evaluation"] = str(output / "metrics.json")
    status["status"] = "complete"
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
