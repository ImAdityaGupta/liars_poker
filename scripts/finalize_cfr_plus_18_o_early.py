#!/usr/bin/env python3
"""Mark O's completed snapshot as its final result before the P wave."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=17_500)
    args = parser.parse_args()
    run = args.output_root.resolve() / "O"
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "paused":
        raise RuntimeError(f"O must be gracefully paused first: {summary}")
    if summary.get("iteration") != args.iteration:
        raise RuntimeError(f"O paused at the wrong iteration: {summary}")
    directory = run / "policy_snapshots" / f"{args.iteration:05d}"
    for name in ("online_policy", "current_policy", "average_policy",
                 "ONLINE_READY.json", "CURRENT_READY.json", "READY.json"):
        if not (directory / name).exists():
            raise FileNotFoundError(directory / name)
    if not (run / "latest_checkpoint.pt").is_file():
        raise FileNotFoundError(run / "latest_checkpoint.pt")
    summary.update(status="complete_early", final_snapshot=f"{args.iteration:05d}",
                   reason="manual early finish after full 500-iteration snapshot",
                   updated_utc=datetime.now(timezone.utc).isoformat())
    stage = summary_path.with_suffix(".tmp")
    stage.write_text(json.dumps(summary, indent=2) + "\n")
    stage.replace(summary_path)
    print(f"O finished early at {args.iteration}; final policies: {directory}")


if __name__ == "__main__":
    main()
