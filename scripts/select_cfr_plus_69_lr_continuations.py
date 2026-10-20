#!/usr/bin/env python3
"""Select two LR-screen arms for the planned 120-minute continuation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


def read_result_rows(path: Path) -> dict[int, dict]:
    rows = {}
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                    rows[int(row["replicate"])] = row
                except (ValueError, KeyError, TypeError):
                    continue
    except FileNotFoundError:
        pass
    return rows


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(staged, path)


def make_plan(root: Path, arms: list[str], min_replicates: int) -> dict | None:
    training_path = root / "training" / "L10.json"
    try:
        training = json.loads(training_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if training.get("status") != "target_reached":
        return None

    scores = {}
    for arm in arms:
        ready = root / "incoming" / arm / "0060m" / "READY.json"
        if not ready.is_file():
            return None
        first = read_result_rows(root / "results" / arm / "0060m" / "J.jsonl")
        second = read_result_rows(root / "results" / arm / "0060m" / "S.jsonl")
        common = sorted(first.keys() & second.keys())
        if len(common) < min_replicates:
            return None
        paired = [0.5 * (first[index]["score"] + second[index]["score"])
                  for index in common]
        scores[arm] = {
            "panel_mean": sum(paired) / len(paired),
            "replicates": len(paired),
            "J_mean": sum(first[index]["score"] for index in common) / len(common),
            "S_mean": sum(second[index]["score"] for index in common) / len(common),
        }
    selected = sorted(arms, key=lambda arm: scores[arm]["panel_mean"], reverse=True)[:2]
    return {
        "status": "selected",
        "selected_arms": selected,
        "selection_rule": f"Top two paired J/S panel means at 0060m; at least {min_replicates} common replicates per arm.",
        "scores": scores,
        "created_utc": utc(),
        "continuation_target_min": 120,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["L1", "L3", "L10"])
    parser.add_argument("--min-replicates", type=int, default=20)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "continuation_plan.json"
    status_path = root / "continuation_status.json"
    atomic_json(status_path, {
        "status": "waiting_for_L10_and_60m_evaluations",
        "selected_arms": [], "updated_utc": utc(),
    })
    while not plan_path.exists():
        plan = make_plan(root, args.arms, args.min_replicates)
        if plan is not None:
            atomic_json(plan_path, plan)
            atomic_json(status_path, {**plan, "updated_utc": utc()})
            print(f"[selected] {' '.join(plan['selected_arms'])} at 60m", flush=True)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
