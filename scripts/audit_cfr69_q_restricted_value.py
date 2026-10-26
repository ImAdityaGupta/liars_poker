"""Exact P1 best response in Q's saved three-claim restricted game.

Uses the same stored continuation columns as the Q solve but independently
optimizes P1's menu, first response, and opening against a frozen P2 first reply.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from liars_poker.serialization import load_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--p2-table", type=Path, required=True)
    ap.add_argument("--d1-column", type=Path, required=True)
    ap.add_argument("--without-d1", action="store_true")
    ap.add_argument("--d1-only", action="store_true")
    ap.add_argument("--export-policy", action="store_true",
                    help="Save optimal opening, first response, and leaf-menu choices")
    ap.add_argument("--snapshot", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine.hands)
    saved = np.load(args.base_table / "hand_pairs.npy")
    if not np.array_equal(pairs, saved):
        raise AssertionError("Hand pair order differs")
    n, k = len(engine.hands), engine.n_claims
    snapshots = [(str(path), torch.as_tensor(np.load(path / "p2_first.npy"),
                                              device="cuda")) for path in args.snapshot]
    columns = [np.load(args.base_table / "values.npy", mmap_mode="r"),
               np.load(args.p2_table / "j_vs_b.npy", mmap_mode="r"),
               np.load(args.p2_table / "call_vs_b.npy", mmap_mode="r"),
               np.load(args.d1_column, mmap_mode="r")]
    assert columns[0].shape == (52394, len(pairs), 2)
    if args.without_d1 and args.d1_only:
        raise ValueError("Choose either original menu or D1 only")
    if args.without_d1:
        columns.pop()
    elif args.d1_only:
        columns = [columns[3]]
    for column in columns[1:]:
        assert column.shape == (52394, len(pairs))
    pairs_t = torch.as_tensor(pairs.astype(np.int64), device="cuda")
    h0, h1 = pairs_t[:, 0], pairs_t[:, 1]
    weights_t = torch.as_tensor(weights, device="cuda", dtype=torch.float64)
    truth = engine.truth
    totals = {name: torch.zeros((n, k), device="cuda", dtype=torch.float64)
              for name, _ in snapshots}
    export_policy = args.d1_only or args.export_policy
    response_actions = ({name: np.full((k, k, n), -2, dtype=np.int16)
                         for name, _ in snapshots} if export_policy else None)
    menu_actions = ({name: np.empty((52394, n), dtype=np.uint8)
                    for name, _ in snapshots} if args.export_policy and not args.d1_only
                    else None)
    p2_weight = {}
    for name, table in snapshots:
        p2_weight[name] = table[:, h1, :].double() * weights_t[None, :, None]
        call_sign = torch.where(truth[:, h0, h1], 1.0, -1.0).double()
        totals[name] = torch.zeros((n, k), device="cuda", dtype=torch.float64)
        for c in range(k):
            totals[name][:, c].index_add_(
                0, h0, p2_weight[name][c, :, 0] * call_sign[c])
    root = 0
    with torch.inference_mode():
        for c in range(k):
            for r in range(c + 1, k):
                best = {}
                for name, _ in snapshots:
                    sign = torch.where(truth[r, h0, h1], -1.0, 1.0).double()
                    call = torch.zeros(n, device="cuda", dtype=torch.float64)
                    call.index_add_(0, h0, p2_weight[name][c, :, r+1] * sign)
                    best[name] = call
                best_action = ({name: torch.full((n,), -1, device="cuda", dtype=torch.int16)
                                for name, _ in snapshots} if export_policy else None)
                for a0 in range(r + 1, k, args.chunk):
                    a1 = min(k, a0 + args.chunk)
                    count = a1 - a0
                    sl = slice(root, root + count)
                    data = (columns[0][sl, :, 0, None] if not args.d1_only else
                            columns[0][sl, :, None])
                    if not args.d1_only:
                        data = np.concatenate((data, *(column[sl, :, None]
                                                       for column in columns[1:])), axis=-1)
                    leaf = torch.as_tensor(data.astype(np.float32), device="cuda").double()
                    for name, _ in snapshots:
                        weighted = leaf * p2_weight[name][c, :, r+1][None, :, None]
                        options = len(columns)
                        sums = torch.zeros((count, n, options), device="cuda", dtype=torch.float64)
                        sums.scatter_add_(1, h0[None, :, None].expand(count, -1, options), weighted)
                        option_value, option_choice = sums.max(dim=2)
                        candidate, location = option_value.max(dim=0)
                        if menu_actions is not None:
                            menu_actions[name][sl] = option_choice.cpu().numpy().astype(np.uint8)
                        if export_policy:
                            improve = candidate > best[name]
                            best_action[name] = torch.where(
                                improve, (location + a0).to(torch.int16), best_action[name])
                        best[name] = torch.maximum(best[name], candidate)
                    root += count
                for name, _ in snapshots:
                    totals[name][:, c] += best[name]
                    if export_policy:
                        response_actions[name][c, r] = best_action[name].cpu().numpy()
            if (c + 1) % 8 == 0:
                print(json.dumps({"opening_claims": c+1, "public_roots": root,
                                  "seconds": time.perf_counter()-started}), flush=True)
    if root != 52394:
        raise AssertionError(f"Expected 52394 roots, found {root}")
    results = {}
    for name, _ in snapshots:
        p1_value = float(totals[name].max(dim=1).values.sum().cpu())
        results[name] = {"p1_value": p1_value,
                         "p2_win_restricted": (1-p1_value)/2}
    if export_policy:
        for index, (name, _) in enumerate(snapshots):
            policy = {"opening": totals[name].argmax(dim=1).cpu().numpy().astype(np.int16),
                      "response": response_actions[name]}
            if menu_actions is not None:
                policy["menu"] = menu_actions[name]
            np.savez(args.output.with_name(args.output.stem + f"_policy_{index}.npz"),
                     **policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": results,
                                       "seconds": time.perf_counter()-started},
                                      indent=2), encoding="utf-8")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
