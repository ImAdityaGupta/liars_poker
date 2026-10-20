from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


WINDOWS = {
    "D8M_source": ("D8M", (45824, 45952, 46080, 46208, 46336)),
    "D8M_best": ("D8M", (42496, 42624, 42752, 42880, 43008)),
    "S8X2_early": ("S8X2", (46464, 46592, 46720, 46848, 46976)),
    "S8X2_dip": ("S8X2", (48640, 48768, 48896, 49024, 49152)),
    "S8X2_recent": ("S8X2", (50688, 50816, 50944, 51072, 51200)),
}


def estimate(values: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(values))
    half_width = float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "low": mean - half_width, "high": mean + half_width}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--games", type=int, default=200000)
    args = parser.parse_args()

    paths = {
        name: [args.root / arm / f"{iteration:08d}i" for iteration in iterations]
        for name, (arm, iterations) in WINDOWS.items()
    }
    count = min(
        args.games,
        *(
            json.loads((path / "summary.json").read_text())["games_per_seat"]
            for window_paths in paths.values()
            for path in window_paths
        ),
    )
    windows: dict[str, np.ndarray] = {}
    for name, window_paths in paths.items():
        scores = np.zeros((count, 2), dtype=np.float64)
        for path in window_paths:
            with (path / "games.jsonl").open() as handle:
                for index in range(count):
                    row = json.loads(next(handle))
                    if row["game"] != index or row["seed"] != 417:
                        raise ValueError(f"Unpaired game at {path}, index {index}")
                    scores[index] += (row["first"] / len(window_paths), row["second"] / len(window_paths))
        windows[name] = scores
    result = {
        "paired_games_per_seat": count,
        "windows": {name: estimate(scores.sum(axis=1) - 1) for name, scores in windows.items()},
        "comparisons": {
            f"{first} minus {second}": estimate((windows[first] - windows[second]).sum(axis=1))
            for first, second in (
                ("S8X2_recent", "S8X2_dip"),
                ("S8X2_recent", "S8X2_early"),
                ("S8X2_recent", "D8M_source"),
                ("S8X2_recent", "D8M_best"),
                ("S8X2_dip", "D8M_best"),
            )
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
