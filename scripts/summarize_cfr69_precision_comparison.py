from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median


def summarize(root: Path) -> list[dict]:
    evaluations = root / "depth1_results.json"
    scored = {}
    if evaluations.exists():
        for result in json.loads(evaluations.read_text()).get("results", []):
            if result.get("snapshot") == "00010500i":
                scored[result["arm"]] = result
    summaries = []
    for mode in ("fp32", "bf16", "tf32", "combined"):
        arm = f"prec_{mode}"
        training = root / arm / "training.jsonl"
        rows = [json.loads(line) for line in training.read_text().splitlines()] if training.exists() else []
        rows = [row for row in rows if 10000 < row["iteration"] <= 10500]
        measured = rows[20:] if len(rows) > 20 else rows
        result = scored.get(arm, {})
        summaries.append({
            "mode": mode,
            "iterations": len(rows),
            "last_iteration": rows[-1]["iteration"] if rows else None,
            "mean_training_iteration_s": (
                60 * (measured[-1]["measured_training_min"]
                      - measured[0]["measured_training_min"]) / (len(measured) - 1)
                if len(measured) > 1 else None
            ),
            "median_traversal_s": median(row["timing"]["traversal_s"] for row in measured)
                                  if measured else None,
            "median_regret_fit_s": median(row["timing"]["regret_training_s"] for row in measured)
                                    if measured else None,
            "median_strategy_fit_s": median(row["timing"]["strategy_training_s"] for row in measured)
                                      if measured else None,
            "mean_sampled_edges": mean(row["action_sampling"]["sampled_claim_edges"]
                                       for row in measured) if measured else None,
            "depth1_score": result.get("exploitability_estimate"),
            "depth1_games_per_seat": result.get("games_per_seat"),
            "depth1_ci": [result.get("low"), result.get("high")] if result else None,
        })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2))


if __name__ == "__main__":
    main()
