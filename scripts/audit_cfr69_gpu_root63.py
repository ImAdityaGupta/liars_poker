"""Compare the isolated GPU CFR+ root with the completed dual-simplex root."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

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
    ap.add_argument("--gpu", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    source, root = args.source, args.source / "roots" / "c00_r04"
    menu = [*json.loads((source / "iteration_22" / "summary.json").read_text())[
        "menu"], "R22"]
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    hands = br.hands
    deal = np.asarray([[adjustment_factor(spec, (), h0) *
                        adjustment_factor(spec, h0, h1) for h1 in hands]
                       for h0 in hands], dtype=np.float64)
    truth = np.stack(br.truth)
    actions = runner.action_list(4, br.k)
    cols = []
    for name in menu:
        if name == "Call":
            arr = np.stack([
                np.where(truth[4], -1.0, 1.0) if a == runner.CALL else
                np.where(truth[a], 1.0, -1.0) for a in actions
            ], axis=0)
        else:
            suffix = "_first_only" if runner.responder_first_only(name) else ""
            arr = np.load(root / f"column_{name}{suffix}.npy", mmap_mode="r")
        cols.append(arr)
    values = np.stack(cols, axis=-1)
    chance = deal * np.load(runner.P22_PATH)[:, 0, None]
    bp = np.asarray(br._probs((1 << 0) | (1 << 4))[:,
                             runner.action_columns(actions)], dtype=np.float64)
    bp /= np.maximum(bp.sum(axis=1, keepdims=True), 1e-30)
    mass = chance.sum(axis=0)
    weights = mass / mass.sum()
    policies = {
        "B": bp,
        "GPU_CFR500": np.load(args.gpu),
        "HiGHS_DS": np.load(root / "policy_P23_ds.npy"),
    }
    baselines = entered_values(values, chance, bp)
    result = {}
    for label, policy in policies.items():
        gain = entered_values(values, chance, policy) - baselines
        result[label] = {
            "weighted_p1_gain_over_B": float(np.dot(weights, gain)),
            "worst_p2_hand_gain_over_B": float(np.min(gain[mass > 1e-15])),
            "guard_violations_over_1e_5": int(np.count_nonzero(gain[mass > 1e-15] < -1e-5)),
            "mean_tv_from_B": float(.5 * np.abs(policy - bp).sum(axis=1).mean()),
        }
    result["GPU_vs_HiGHS_DS"] = {
        "mean_tv": float(.5 * np.abs(policies["GPU_CFR500"] -
                                     policies["HiGHS_DS"]).sum(axis=1).mean()),
        "max_abs_action_prob_diff": float(np.max(np.abs(
            policies["GPU_CFR500"] - policies["HiGHS_DS"]))),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
