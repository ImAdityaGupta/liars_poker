"""Replace one meta iteration's provisional snapshot score with its final score."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.rescore_cfr69_nested_snapshots import point
from scripts.run_cfr69_nested_table_first import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trend", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--meta-iteration", type=int, required=True)
    ap.add_argument("--cfr-iteration", type=int,
                    help="Defaults to the iteration encoded in metrics.snapshot")
    args = ap.parse_args()
    trend = json.loads(args.trend.read_text(encoding="utf-8"))
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    snapshot_name = Path(metrics["snapshot"]).name
    if not snapshot_name.startswith("snapshot_"):
        raise ValueError(f"Unexpected evaluated snapshot: {snapshot_name}")
    iteration = int(snapshot_name.removeprefix("snapshot_"))
    if args.cfr_iteration is not None and args.cfr_iteration != iteration:
        raise ValueError("Requested CFR iteration differs from evaluated snapshot")
    score = metrics["fresh_d1"]["details"]
    new_point = point(iteration, score, float(score["seconds"]),
                      args.meta_iteration)
    trend["points"] = [p for p in trend["points"] if not (
        p["meta_iteration"] == args.meta_iteration and
        p["cfr_iteration"] == iteration)] + [new_point]
    trend["points"].sort(key=lambda p: (p["meta_iteration"], p["cfr_iteration"]))
    write_json(args.trend, trend)
    print(json.dumps(new_point), flush=True)


if __name__ == "__main__":
    main()
