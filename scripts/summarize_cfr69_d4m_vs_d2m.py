"""Compare D4M and D2M depth-one scores at matched nominal edge counts."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path


def paired_difference(first_path: Path, second_path: Path, count: int) -> tuple[float, float]:
    mean = 0.0
    squared_deviation = 0.0
    with first_path.open(encoding="utf-8") as first, second_path.open(encoding="utf-8") as second:
        for sample_count in range(1, count + 1):
            first_row = json.loads(next(first))
            second_row = json.loads(next(second))
            if first_row["game"] != second_row["game"]:
                raise ValueError(f"Game indices differ at row {sample_count}")
            difference = (first_row["first"] + first_row["second"]
                          - second_row["first"] - second_row["second"])
            delta = difference - mean
            mean += delta / sample_count
            squared_deviation += delta * (difference - mean)
    half_width = 1.96 * sqrt(squared_deviation / (count - 1) / count)
    return mean, half_width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Evaluator depth1_call directory")
    parser.add_argument("--first", type=Path, help="First snapshot directory for a single paired comparison")
    parser.add_argument("--second", type=Path, help="Second snapshot directory for a single paired comparison")
    args = parser.parse_args()
    if (args.first is None) != (args.second is None):
        parser.error("Provide both --first and --second")
    if args.first is not None:
        first_summary = json.loads((args.first / "summary.json").read_text(encoding="utf-8"))
        second_summary = json.loads((args.second / "summary.json").read_text(encoding="utf-8"))
        count = min(first_summary["games_per_seat"], second_summary["games_per_seat"])
        difference, half_width = paired_difference(
            args.first / "games.jsonl", args.second / "games.jsonl", count)
        print(json.dumps({"first": str(args.first), "second": str(args.second),
                          "paired_games_per_seat": count, "difference_first_minus_second": difference,
                          "ci95": [difference - half_width, difference + half_width]}))
        return
    for summary_path in sorted((args.root / "D4M").glob("*/summary.json")):
        d4m = json.loads(summary_path.read_text(encoding="utf-8"))
        d2m_iteration = 36500 + 2 * (d4m["iteration"] - 36500)
        d2m_directory = args.root / "D2M" / f"{d2m_iteration:08d}i"
        d2m_summary = d2m_directory / "summary.json"
        if not d2m_summary.exists():
            continue
        d2m = json.loads(d2m_summary.read_text(encoding="utf-8"))
        count = min(d4m["games_per_seat"], d2m["games_per_seat"])
        if count < 2:
            continue
        difference, half_width = paired_difference(
            summary_path.parent / "games.jsonl", d2m_directory / "games.jsonl", count)
        print(json.dumps({"total_edges_billion": 16 + 4 * (d4m["iteration"] - 36500) / 1000,
                          "d4m_iteration": d4m["iteration"], "d2m_iteration": d2m_iteration,
                          "d4m_score": d4m["exploitability_estimate"],
                          "d2m_score": d2m["exploitability_estimate"],
                          "paired_games_per_seat": count,
                          "difference_d4m_minus_d2m": difference,
                          "ci95": [difference - half_width, difference + half_width]}))


if __name__ == "__main__":
    main()
