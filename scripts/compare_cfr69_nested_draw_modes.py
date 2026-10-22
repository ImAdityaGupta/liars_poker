"""Compare actual continuation-worker timing across draw-generation modes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, required=True)
    args = ap.parse_args()
    triples = list(combinations(range(69), 3))
    records = defaultdict(list)
    for worker in range(8):
        session = -1
        previous = None
        for line in (args.logs / f"worker_{worker}.log").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "check_public_index" in row:
                session += 1
                previous = None
            if "completed_items" not in row:
                continue
            if previous is not None:
                begin, end = int(previous["completed_items"]), int(row["completed_items"])
                latest = [triples[330 + worker + 8 * item][2]
                          for item in range(begin, end)]
                duration = row["elapsed_seconds"] - previous["elapsed_seconds"]
                if latest and duration >= 0:
                    records[session].append((latest, duration))
            previous = row
    output = {}
    for session, blocks in sorted(records.items()):
        X = np.asarray([[sum((69 - claim) ** power for claim in latest)
                         for power in range(4)] for latest, _ in blocks], dtype=float)
        y = np.asarray([seconds for _, seconds in blocks], dtype=float)
        coefficients, _ = nnls(X, y)
        histories = sum(len(latest) for latest, _ in blocks)
        output[session] = {"blocks": len(blocks), "histories": histories,
                           "seconds_per_history_raw": float(y.sum() / histories),
                           "fitted_seconds_at_latest_claim": {
                               claim: float(sum(coef * (69 - claim) ** power
                                                for power, coef in enumerate(coefficients)))
                               for claim in (20, 30, 40, 50, 60)},
                           "fit_rmse_per_block": float(np.sqrt(np.mean((X @ coefficients-y)**2)))}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
