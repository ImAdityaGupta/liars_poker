"""Select public response roots by equal-weight B/J/R22 game mass."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main(args):
    data = {}
    hashes = {}
    for name in ("B", "J", "R22"):
        path = args.reports / f"p22_{name}_first_response_root_mass.json"
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        data[name] = json.loads(raw)
    mass = {
        name: {(int(row["c"]), int(row["r"])): float(row["game_mass"])
               for row in data[name]["all_roots"]}
        for name in data
    }
    rows = {(int(row["c"]), int(row["r"])): int(row["raised_leaf_rows"])
            for name in data for row in data[name]["all_roots"]}
    total_rows = data["R22"]["all_root_raised_leaf_rows"]
    ranked = sorted(rows,
                    key=lambda root: (-sum(mass[name].get(root, 0.0)
                                           for name in data) / len(data), root))
    result = {"selection": "descending equal-weight mean game mass across B, J, R22",
              "source_report_sha256": hashes, "total_raised_leaf_rows": total_rows,
              "panels": {}}
    for size in args.sizes:
        panel = ranked[:size]
        work = sum(rows[root] for root in panel)
        result["panels"][str(size)] = {
            "roots": [{"c": c, "r": r} for c, r in panel],
            "raised_leaf_rows": work,
            "fraction_of_full_leaf_rows": work / total_rows,
            "game_mass": {name: sum(mass[name].get(root, 0.0)
                                    for root in panel) for name in data},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({size: {key: val for key, val in panel.items()
                             if key != "roots"}
                      for size, panel in result["panels"].items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
