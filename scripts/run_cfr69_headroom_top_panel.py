"""Create a top-panel headroom-target response overlay while the main LP run continues."""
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
from scripts.pilot_cfr69_headroom_target import solve_target, summary
from scripts.test_cfr69_guard_objective import entered_values, solve_constrained


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roots", type=int, default=25)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--time-limit", type=float, default=1800)
    ap.add_argument("--method", choices=["highs", "highs-ipm", "highs-ds"],
                    default="highs-ipm")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    menu = [*json.loads((args.source / "iteration_22" / "summary.json")
                        .read_text(encoding="utf-8"))["menu"], "R22"]
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    hands = br.hands
    deal = np.asarray([[adjustment_factor(spec, (), h0) *
                        adjustment_factor(spec, h0, h1) for h1 in hands]
                       for h0 in hands], dtype=np.float64)
    truth = np.stack(br.truth)
    for index in range(args.roots):
        if index % args.shards != args.shard:
            continue
        c, r = panel[index]
        source_root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        out_root = args.out / "roots" / f"c{c:02d}_r{r:02d}"
        result_path = out_root / "summary.json"
        if result_path.exists():
            continue
        ordinary_path = source_root / "policy_P23.npy"
        waited = time.monotonic()
        while not ordinary_path.exists():
            if time.monotonic() - waited > 3600:
                raise TimeoutError(f"P23 ordinary policy not ready: {ordinary_path}")
            time.sleep(5)
        started = time.monotonic()
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(source_root / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                        np.where(truth[action], 1.0, -1.0))
        values = np.stack([
            call if name == "Call" else np.load(
                source_root / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
                mmap_mode="r") for name in menu], axis=-1)
        chance = deal * opening[:, c, None]
        mass = chance.sum(axis=0)
        active = np.flatnonzero(mass > 1e-15)
        blueprint = np.asarray(
            br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
            dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        ordinary = np.load(ordinary_path).astype(np.float64)
        baseline = entered_values(values, chance, blueprint)
        ordinary_gain = np.maximum(entered_values(values, chance, ordinary) - baseline, 0.0)
        headroom = np.zeros(len(mass), dtype=np.float64)
        for y in active:
            supported = chance[:, y] > 0
            local, _ = solve_constrained(
                values[:, supported, y:y+1, :], chance[supported, y:y+1],
                np.zeros(1), 0.0, args.time_limit, enforce_guard=False)
            headroom[y] = max(0.0, entered_values(
                values[:, supported, y:y+1, :], chance[supported, y:y+1], local)[0]
                - baseline[y])
        available = np.maximum(headroom - args.tau, 0.0)
        eligible = (available > 1e-8) & (mass > 1e-15)
        ratios = ordinary_gain[eligible] / available[eligible]
        sorted_indices = np.argsort(ratios)
        sorted_weights = mass[eligible][sorted_indices]
        alpha = (min(1.0, float(ratios[sorted_indices[np.searchsorted(
            np.cumsum(sorted_weights), 0.5 * sorted_weights.sum())]]))
                 if len(ratios) else 0.0)
        targets = alpha * available
        if alpha < 1e-8:
            targeted = ordinary.copy()
            lp = {"reused_ordinary": True}
        else:
            targeted, lp = solve_target(
                values, chance, baseline, targets, args.beta, args.time_limit,
                method=args.method)
        gain = entered_values(values, chance, targeted) - baseline
        if np.min(gain[active]) < -1.1e-5:
            raise AssertionError(f"Target policy violates estimated guard at {(c, r)}")
        out_root.mkdir(parents=True, exist_ok=True)
        tmp = out_root / "target_policy.tmp.npy"
        np.save(tmp, targeted.astype(np.float32))
        tmp.replace(out_root / "target_policy.npy")
        np.save(out_root / "headroom.npy", headroom.astype(np.float32))
        result = {
            "root": [c, r], "index": index, "alpha": alpha, "tau": args.tau,
            "beta": args.beta, "menu": menu, "targeted_hands": int(np.count_nonzero(targets > 0)),
            "elapsed_seconds": time.monotonic() - started,
            "mean_tv_target_vs_ordinary": float(
                0.5 * np.abs(targeted - ordinary).sum(axis=1).mean()),
            "ordinary": summary(values, chance, blueprint, ordinary, targets),
            "target": summary(values, chance, blueprint, targeted, targets),
            "target_lp": lp,
        }
        runner.atomic_json(result_path, result)
        print(json.dumps({"root": [c, r], "index": index,
                          "elapsed_seconds": round(result["elapsed_seconds"], 2),
                          "tv": round(result["mean_tv_target_vs_ordinary"], 5)}),
              flush=True)


if __name__ == "__main__":
    main()
