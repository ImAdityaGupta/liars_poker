from __future__ import annotations

import argparse
import json
from pathlib import Path


def read(path: Path) -> dict[int, tuple[float, float]]:
    return {row["game"]: (row["first"], row["second"])
            for row in (json.loads(line) for line in path.read_text().splitlines())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    reference = read(args.reference)
    candidate = read(args.candidate)
    if reference.keys() != candidate.keys():
        raise ValueError("Game indices differ")
    difference = max(abs(first - second)
                     for game in reference
                     for first, second in zip(reference[game], candidate[game]))
    print(json.dumps({"games": len(reference), "max_score_difference": difference}))
    if difference > 1e-6:
        raise AssertionError("Evaluation scores changed")


if __name__ == "__main__":
    main()
