"""Solve a disjoint shard of saved 69-claim first-response roots with a guarded LP."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values, solve_constrained


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("iteration", type=int)
    ap.add_argument("worker_index", type=int)
    ap.add_argument("worker_count", type=int)
    ap.add_argument("menu_json")
    args = ap.parse_args()
    if args.menu_json == "from_previous":
        previous = json.loads((runner.RUN / f"iteration_{args.iteration-1:02d}" /
                               "summary.json").read_text(encoding="utf-8"))
        menu = [*previous["menu"], f"R{args.iteration-1}"]
    else:
        menu = json.loads(args.menu_json)
    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    hands = br.hands
    deal = np.asarray([[adjustment_factor(spec, (), h0) *
                        adjustment_factor(spec, h0, h1) for h1 in hands]
                       for h0 in hands], dtype=np.float64)
    truth = np.stack(br.truth)
    method = os.environ.get("CFR69_LP_METHOD", "highs")
    time_limit = float(os.environ.get("CFR69_LP_TIME_LIMIT", "900"))
    output_suffix = os.environ.get("CFR69_LP_OUTPUT_SUFFIX", "")
    if output_suffix and (not output_suffix.startswith("_") or
                          not output_suffix[1:].replace("_", "").isalnum()):
        raise ValueError("CFR69_LP_OUTPUT_SUFFIX must be an underscore-prefixed label")
    for index, (c, r) in enumerate(panel):
        if index % args.worker_count != args.worker_index:
            continue
        root_dir = runner.RUN / "roots" / f"c{c:02d}_r{r:02d}"
        target = root_dir / f"policy_P{args.iteration:02d}{output_suffix}.npy"
        if target.exists():
            continue
        started = time.monotonic()
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(root_dir / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                        np.where(truth[action], 1.0, -1.0))
        values = np.stack([
            call if name == "Call" else np.load(
                root_dir / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
                mmap_mode="r") for name in menu], axis=-1)
        chance = deal * opening[:, c, None]
        blueprint = np.asarray(
            br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
            dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        candidate, details = solve_constrained(
            values, chance, outside, 1e-6, time_limit, method=method)
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        gain = entered_values(values, chance, candidate) - entered_values(
            values, chance, blueprint)
        if np.min(gain[active], initial=0.0) < -1.1e-5:
            raise AssertionError(f"Root {(c, r)} violates estimated B guard")
        tmp = target.with_suffix(".tmp.npy")
        np.save(tmp, candidate.astype(np.float32))
        tmp.replace(target)
        runner.atomic_json(root_dir / f"lp_P{args.iteration:02d}{output_suffix}.json", {
            "root": [c, r], "iteration": args.iteration, "menu": menu,
            "min_estimated_p1_gain_by_p2_hand": float(np.min(gain[active])),
            "max_estimated_p1_gain_by_p2_hand": float(np.max(gain[active])),
            "elapsed_seconds": time.monotonic() - started, **details})
        print(json.dumps({"root": [c, r], "elapsed_seconds": round(
            time.monotonic() - started, 2), "lp_seconds": details["lp_seconds"]}),
            flush=True)


if __name__ == "__main__":
    main()
