"""Benchmark exact Call-horizon gadget CFR+ using saved LP rows, without LP calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.solve_cfr69_call_horizon_cfr import solve_call_horizon_cfr
from scripts.solve_cfr69_call_horizon_lp import p2_hand_values


def select_roots(records: list[dict], count: int) -> list[dict]:
    third = [row for row in records if len(row["history"]) == 4 and
             row.get("status") != "forced_call"]
    third_by_mass = sorted(third, key=lambda row: -row["root_mass"])
    third_by_time = sorted(third, key=lambda row: -row["lp_seconds"])
    third_by_last = sorted(third, key=lambda row: row["history"][-1])
    chosen: list[dict] = []
    seen = set()
    def add(row: dict) -> None:
        key = tuple(row["history"])
        if key not in seen and len(chosen) < count:
            seen.add(key)
            chosen.append(row)
    for row in third_by_mass[:max(1, count // 3)]:
        add(row)
    for row in third_by_time[:max(1, count // 3)]:
        add(row)
    for pos in np.linspace(0, len(third_by_last) - 1, count, dtype=int):
        add(third_by_last[int(pos)])
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--saved-lp", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--indices", nargs="+", type=int,
                    help="One-based positions within the selected root list")
    ap.add_argument("--iterations", nargs="+", type=int, default=[100, 300, 1000])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(base, depth=1)
    truth = np.stack(br.truth)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy",
                                       args.snapshot / "response.npy")
    source = json.loads((args.saved_lp / "root_records.json").read_text(encoding="utf-8"))
    roots = select_roots(source, args.count)
    if args.indices:
        roots = [roots[index - 1] for index in args.indices]
    results = []
    with np.load(args.saved_lp / "rows.npz") as saved:
        for index, row in enumerate(roots):
            history = tuple(row["history"])
            hid = sum(1 << claim for claim in history)
            chance, _ = counterfactual_pair_weights(spec, br.hands, prefix, history)
            actions = [-1, *range(history[-1] + 1, br.k)]
            columns = [0 if action == -1 else action + 1 for action in actions]
            reference = br._probs(hid)[:, columns].astype(np.float64)
            reference /= reference.sum(axis=1, keepdims=True)
            lp = saved[f"h{hid}"][:, columns].astype(np.float64)
            mass = chance.sum(axis=0)
            conditional = np.divide(chance, mass[None], out=np.zeros_like(chance),
                                    where=mass[None] > 0)
            old = p2_hand_values(reference, conditional, truth, history[-1])
            lp_value = p2_hand_values(lp, conditional, truth, history[-1])
            one = {"history": history, "claim": history[-1],
                   "actions": len(actions), "saved_lp_seconds": row["lp_seconds"],
                   "saved_lp_entered_value": float(mass @ lp_value),
                   "saved_lp_min_hand_gain": float(np.min((lp_value - old)[mass > 0])),
                   "cfr": []}
            for iterations in args.iterations:
                _, audit = solve_call_horizon_cfr(
                    chance, truth, history[-1], reference,
                    iterations=iterations, device=args.device)
                audit["entered_value_gap_to_saved_lp"] = (
                    audit["entered_value"] - one["saved_lp_entered_value"])
                one["cfr"].append(audit)
                print(json.dumps({"root": index + 1, "total": len(roots),
                                  "history": history, **audit}), flush=True)
            results.append(one)
            (args.output / "results.json").write_text(json.dumps({
                "device": args.device, "iterations": args.iterations,
                "roots": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
