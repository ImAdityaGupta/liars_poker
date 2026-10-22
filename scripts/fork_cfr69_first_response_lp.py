"""Fork completed gadget iterations into a guarded-LP continuation without copying value tables."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--last-iteration", type=int, required=True)
    args = ap.parse_args()
    source, dest = args.source.resolve(), args.dest.resolve()
    if dest.exists() or not source.is_dir():
        raise ValueError("Source must exist and destination must be new")
    summaries = [source / f"iteration_{i:02d}" / "summary.json"
                 for i in range(1, args.last_iteration + 1)]
    if not all(path.is_file() for path in summaries):
        raise ValueError("A completed source iteration summary is missing")
    roots = sorted((source / "roots").iterdir())
    if len(roots) != 100:
        raise ValueError(f"Expected 100 saved roots, found {len(roots)}")
    for root in roots:
        if not (root / f"column_R{args.last_iteration}_first_only.npy").is_file():
            raise ValueError(f"Latest responder column missing at {root.name}")
        for i in range(1, args.last_iteration + 1):
            if not (root / f"policy_P{i:02d}.npy").is_file():
                raise ValueError(f"Policy P{i:02d} missing at {root.name}")
    dest.mkdir(parents=True)
    shutil.copy2(source / "baseline.json", dest / "baseline.json")
    for summary in summaries:
        target = dest / summary.parent.name / "summary.json"
        target.parent.mkdir(parents=True)
        shutil.copy2(summary, target)
    linked = 0
    for root in roots:
        for file in root.glob("column_*.npy"):
            link_or_copy(file, dest / "roots" / root.name / file.name)
            linked += 1
        for i in range(1, args.last_iteration + 1):
            file = root / f"policy_P{i:02d}.npy"
            link_or_copy(file, dest / "roots" / root.name / file.name)
            linked += 1
    (dest / "fork.json").write_text(json.dumps({
        "source": str(source), "last_completed_gadget_iteration": args.last_iteration,
        "first_guarded_lp_iteration": args.last_iteration + 1,
        "linked_immutable_tables_and_policies": linked,
        "policy": "P22 opening, P1 first response at 100 roots, B later",
    }, indent=2), encoding="utf-8")
    print(f"Forked {len(roots)} roots and {linked} immutable files into {dest}")


if __name__ == "__main__":
    main()
