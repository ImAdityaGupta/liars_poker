"""Print the expensive Python calls in a cProfile experiment run."""
from __future__ import annotations

import argparse
import json
import pstats
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", type=Path)
    ap.add_argument("--top", type=int, default=35)
    args = ap.parse_args()
    stats = pstats.Stats(str(args.profile))
    records = []
    for (filename, line, name), (calls, primitive, own, cumulative, _) in stats.stats.items():
        if cumulative < .1:
            continue
        records.append({"function": f"{Path(filename).name}:{line}:{name}",
                        "calls": calls, "own_s": round(own, 3),
                        "cumulative_s": round(cumulative, 3)})
    print(json.dumps(sorted(records, key=lambda x: -x["cumulative_s"])
                     [:args.top], indent=2))


if __name__ == "__main__":
    main()
