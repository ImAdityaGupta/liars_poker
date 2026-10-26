"""Read saved experiment metrics for the October 26 documentation audit.

No policy inference, training, or artifact mutation; writes JSON to stdout.
"""
from pathlib import Path
import json


def main():
    result = {}
    roots = {
        "M": Path("artifacts/cfr69_nested_meta_20261021"),
        "Q": Path("artifacts/cfr69_p2_nested_meta_20261023"),
        "R": Path("artifacts/cfr69_r_meta_20261024"),
    }
    for series, root in roots.items():
        files = list(root.glob("evaluation_*/metrics.json"))
        files += list(root.glob("evaluation_*/optimized_early_d1/metrics.json"))
        files += list(root.glob("evaluation_*/fixed/metrics.json"))
        if series == "Q":
            files += list(root.glob("evaluation_*/checkpoint_curve/snapshot_02000/metrics.json"))
            files += list(root.glob("q01_frozen_d1_early_curve_*/snapshot_02000/metrics.json"))
        result[series] = {str(p): json.loads(p.read_text()) for p in sorted(set(files))}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
