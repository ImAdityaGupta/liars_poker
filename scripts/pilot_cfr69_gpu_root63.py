"""Try the existing GPU root-gadget CFR+ solver on the P23 outlier root."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c", type=int, default=0)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    c, r = args.c, args.r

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
    root_dir = args.source / "roots" / f"c{c:02d}_r{r:02d}"
    actions = runner.action_list(r, br.k)
    call = np.empty_like(np.load(root_dir / "column_B.npy", mmap_mode="r"))
    for ai, action in enumerate(actions):
        call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                    np.where(truth[action], 1.0, -1.0))
    values = np.stack([
        call if name == "Call" else np.load(
            root_dir / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
            mmap_mode="r") for name in menu], axis=-1).astype(np.float32, copy=False)
    chance = deal * opening[:, c, None]
    blueprint = np.asarray(
        br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
        dtype=np.float64)
    blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
    outside = runner.root_outside(values, chance, blueprint)
    baseline = entered_values(values, chance, blueprint)

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    started = time.monotonic()
    candidate, enter, leaf = runner.solve_guarded(
        values, chance, blueprint, outside, iterations=args.iterations,
        device=args.device)
    solve_seconds = time.monotonic() - started
    candidate = np.asarray(candidate, dtype=np.float64)

    def gain_at(mix: float) -> np.ndarray:
        policy = (1.0 - mix) * blueprint + mix * candidate
        return entered_values(values, chance, policy) - baseline

    mix = 1.0
    gain = gain_at(mix)
    active = chance.sum(axis=0) > 1e-15
    if np.min(gain[active]) < -1e-6:
        lo, hi = 0.0, 1.0
        for _ in range(36):
            mid = (lo + hi) / 2.0
            if np.min(gain_at(mid)[active]) >= -1e-6:
                lo = mid
            else:
                hi = mid
        mix = lo
        candidate = (1.0 - mix) * blueprint + mix * candidate
        gain = entered_values(values, chance, candidate) - baseline

    target = args.out / "policy_P23_gpu_root63.npy"
    np.save(target, candidate.astype(np.float32))
    mass = chance.sum(axis=0)
    weights = mass / mass.sum()
    result = {
        "root": [c, r], "menu": menu, "actions": len(actions),
        "iterations": args.iterations, "device": args.device,
        "solve_seconds": solve_seconds,
        "guard_repair_mix_from_blueprint": mix,
        "mean_tv_from_blueprint": float(.5 * np.abs(candidate-blueprint).sum(axis=1).mean()),
        "weighted_entered_p1_gain_over_blueprint": float(np.dot(weights, gain)),
        "worst_active_p2_hand_gain": float(np.min(gain[active])),
        "guard_violations_over_1e_5": int(np.count_nonzero(gain[active] < -1e-5)),
        "mean_gadget_enter_probability": float(np.mean(enter[:, 0])),
        "min_gadget_enter_probability": float(np.min(enter[:, 0])),
        "policy_path": str(target),
    }
    runner.atomic_json(args.out / "gpu_root63_summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
