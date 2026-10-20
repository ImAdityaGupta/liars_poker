from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from statistics import median


def summarize(parent):
    result = {}
    for arm in ("L1", "L3", "L10", "E42", "E82", "E43", "E20"):
        run = parent / ("cfr69_lr_screen_20261013" if arm.startswith("L")
                        else "cfr69_edge_allocation_20261014") / arm
        config = json.loads((run / "manifest.json").read_text())["settings"]
        rows = deque(maxlen=100)
        with (run / "training.jsonl").open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    row = json.loads(line)
                    if row["iteration"] > 100:
                        rows.append(row)
        values = []
        for row in rows:
            sampling = row["action_sampling"]
            edges = sampling["sampled_claim_edges"]
            timing = row["timing"]
            fit = timing["regret_training_s"] + timing["strategy_training_s"]
            values.append({
                "roots": sum(row["roots_by_player"]), "edges": edges,
                "traversal_s": timing["traversal_s"], "fitting_s": fit,
                "traversal_us_per_edge": 1e6 * timing["traversal_s"] / edges,
                "traversal_fit_ratio": timing["traversal_s"] / fit,
                "traversal_batches": sum((count + config["traversal_batch_size"] - 1)
                                          // config["traversal_batch_size"] for count in row["roots_by_player"]),
                "opponent_rows_per_own_edge": sampling["opponent_expanded_edges"] / edges,
                "regret_rows_per_own_edge": sum(row["regret_records"]) / edges,
                "p1_regret_rows": row["regret_records"][0],
                "p2_regret_rows": row["regret_records"][1],
            })
        result[arm] = {"iterations": [rows[0]["iteration"], rows[-1]["iteration"]],
                       "training_min": [rows[0]["measured_training_min"], rows[-1]["measured_training_min"]],
                       "traversal_batch_size": config["traversal_batch_size"],
                       "median": {key: median(row[key] for row in values) for key in values[0]},
                       "total_traversal_s": sum(row["traversal_s"] for row in values),
                       "total_edges": sum(row["edges"] for row in values)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.parent), indent=2) + "\n")


if __name__ == "__main__":
    main()
