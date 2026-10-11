#!/usr/bin/env python3
"""Exact reach-weighted linear average of a fork's saved current policies, evaluated exactly.

Separates the quality of the iterates' average from O4 fitting: if one fork's saved
iterates are individually better but their exact average is worse, their errors cancel less.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

import numpy as np

from evaluate_cfr_plus_18_fit_snapshot import compile_current
from liars_poker.algo.br_exact_dense_to_dense import best_response_dense
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.serialization import load_policy

V_STAR = 0.5373


def exploit(dense) -> dict:
    _, log = best_response_dense(dense.spec, dense, store_state_values=False)
    p1, p2 = log["computer"].exploitability()
    return {"exploitability": p1 + p2 - 1, "vs_p2_strategy": p1 - V_STAR, "vs_p1_strategy": p2 - (1 - V_STAR)}


def own_reach(dense):
    actor0 = (dense.popcount & 1) == 0
    return np.where(actor0[:, None], dense.L_pid0, dense.L_pid1)


def main() -> None:
    root = Path(sys.argv[1])
    old_dir = Path(sys.argv[2])  # C's O4 average_policy at the fork point
    old, _ = load_policy(str(old_dir))
    old_dense = compile_neural_to_dense(old)
    old_dense.recompute_likelihoods()
    print("old O4 average", json.dumps(exploit(old_dense)), flush=True)
    alpha = 20000 ** 2 / 24000 ** 2  # linear weights: share of iterations 1..20000 in the average at 24000
    out = {}
    for arm in sys.argv[3:]:
        snaps = sorted((root / arm / "policy_snapshots").iterdir(), key=lambda p: int(p.name))
        num = den = None
        template = None
        for snap in snaps:
            t = int(snap.name)
            policy, _ = load_policy(str(snap / "current_policy"))
            dense = compile_current(policy)
            dense.recompute_likelihoods()
            actor0 = (dense.popcount & 1) == 0
            own = np.where(actor0[:, None], dense.L_pid0, dense.L_pid1)  # own reach of the actor at each (hid, hand)
            w = t * own[:, :, None]
            num = w * dense.S if num is None else num + w * dense.S
            den = w if den is None else den + w
            template = dense
        avg = template
        legal = avg.legal_mask[:, None, :].astype(np.float64)
        uniform = legal / np.maximum(legal.sum(axis=2, keepdims=True), 1)
        avg.S = np.where(den > 0, num / np.where(den > 0, den, 1), uniform).astype(avg.S.dtype)
        avg.recompute_likelihoods()
        out[arm] = {"snapshots": [s.name for s in snaps], "window": exploit(avg)}
        # Sequence-form mixture: realization plans combine linearly, behaviour = plan ratio.
        lo_, lw = own_reach(old_dense), own_reach(avg)
        a = alpha * lo_[:, :, None]
        b = (1 - alpha) * lw[:, :, None]
        mixed = old_dense
        mixed.S = np.where(a + b > 0, (a * old_dense.S + b * avg.S) / np.where(a + b > 0, a + b, 1), avg.S).astype(old_dense.S.dtype)
        mixed.recompute_likelihoods()
        out[arm]["old_plus_window"] = exploit(mixed)
        old_dense, _ = load_policy(str(old_dir))
        old_dense = compile_neural_to_dense(old_dense)
        old_dense.recompute_likelihoods()
        print(arm, json.dumps(out[arm]), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
