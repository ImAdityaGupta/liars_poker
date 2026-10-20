from __future__ import annotations

import argparse
import json
from pathlib import Path


def recover(run_root: Path) -> dict:
    recovered = {}
    for arm in ("L1", "L3", "L10"):
        run = run_root / arm
        snapshots = {
            path.parent.name: json.loads(path.read_text())
            for path in (run / "snapshots").glob("*/READY.json")
        }
        wanted = {metadata["iteration"] for metadata in snapshots.values()}
        totals = {}
        with (run / "training.jsonl").open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["iteration"] in wanted:
                    total = row["cumulative_sampled_claim_edges"]
                    if row["iteration"] in totals and totals[row["iteration"]] != total:
                        raise ValueError(f"Conflicting edge totals for {arm} iteration {row['iteration']}")
                    totals[row["iteration"]] = total
        recovered[arm] = {}
        for snapshot, metadata in snapshots.items():
            iteration = metadata["iteration"]
            if iteration not in totals:
                raise ValueError(f"Missing exact training row for {arm}/{snapshot}")
            recovered[arm][snapshot] = {
                "iteration": iteration,
                "cumulative_sampled_claim_edges": totals[iteration],
                "source": "training.jsonl cumulative total including shared prefix",
            }
    return recovered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    recovered = recover(args.run_root)
    args.output.write_text(json.dumps(recovered, indent=2) + "\n")
    print(f"Recovered {sum(map(len, recovered.values()))} exact snapshot edge totals")


if __name__ == "__main__":
    main()
