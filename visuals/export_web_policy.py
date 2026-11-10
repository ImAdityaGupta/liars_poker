"""Export a NeuralPolicy for the in-browser Bluffy game (personal site).

Writes <out>.json (spec, claim list, layer layout) and <out>.bin (raw little-endian weights).
Optionally writes test vectors computed with the PyTorch policy, so the JS port can be checked.

    python visuals/export_web_policy.py <policy_dir> <out_prefix> [--fp16] [--tests tests.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from liars_poker.core import possible_starting_hands  # noqa: E402
from liars_poker.env import rules_for_spec  # noqa: E402
from liars_poker.infoset import CALL, InfoSet  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402


def claim_label(rules, idx):
    kind, rank = rules.claims[idx]
    if kind == "TwoPair":
        low, high = rules.two_pair_ranks[rank]
        return {"kind": kind, "ranks": [high, low]}
    if kind == "FullHouse":
        trip, pair = rules.full_house_ranks[rank]
        return {"kind": kind, "ranks": [trip, pair]}
    return {"kind": kind, "ranks": [rank]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy_dir")
    ap.add_argument("out_prefix")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--tests", help="write PyTorch test vectors here")
    ap.add_argument("--n-tests", type=int, default=200)
    a = ap.parse_args()

    policy, spec = load_policy(a.policy_dir)
    if type(policy).__name__ != "NeuralPolicy" or policy.encoder.claim_probability_features:
        raise SystemExit("only plain NeuralPolicy (no claim-probability features) is supported")
    if not spec.suit_symmetry:
        raise SystemExit("only suit-symmetric specs are supported")
    rules = rules_for_spec(spec)
    dtype = np.float16 if a.fp16 else np.float32

    layers, chunks, offset = [], [], 0
    for prefix, model in (("p1", policy.model_p1), ("p2", policy.model_p2)):
        linears = [m for m in model.net if hasattr(m, "weight")]
        for lin in linears:
            w = lin.weight.detach().cpu().numpy().astype(dtype)
            b = lin.bias.detach().cpu().numpy().astype(dtype)
            layers.append({"seat": prefix, "out": int(w.shape[0]), "in": int(w.shape[1]), "w": offset, "b": offset + w.size})
            chunks += [w.ravel(), b.ravel()]
            offset += w.size + b.size
    blob = np.concatenate(chunks).astype(dtype)
    out = Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".bin").write_bytes(blob.astype(blob.dtype.newbyteorder("<")).tobytes())
    meta = {
        # (allow_exact: a last output column for EXACT, after CALL and the claims)
        "spec": {"ranks": spec.ranks, "suits": spec.suits, "hand_size": spec.hand_size, "claim_kinds": list(spec.claim_kinds),
                 **({"allow_exact": True} if getattr(spec, "allow_exact", False) else {}),
                 # (hand_size_p2: P2's hand size when it differs from P1's; P1 opens)
                 **({"hand_size_p2": spec.hand_size_p2} if getattr(spec, "asymmetric_hands", False) else {})},
        "claims": [claim_label(rules, i) for i in range(len(rules.claims))],
        "input_dim": policy.encoder.input_dim,
        "action_dim": policy.encoder.action_dim,
        "dtype": "float16" if a.fp16 else "float32",
        "layers": layers,
        "source": str(a.policy_dir).replace("\\", "/"),
    }
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"wrote {out.with_suffix('.bin')} ({blob.nbytes / 1e6:.2f} MB) and {out.with_suffix('.json')}")

    if a.tests:
        rng = random.Random(0)
        hands = [possible_starting_hands(spec, pid) for pid in (0, 1)]   # each seat's own size
        tests = []
        for _ in range(a.n_tests):
            history, last = [], None
            for _ in range(rng.randrange(0, 6)):
                raises = [x for x in rules.legal_actions_from_last(last) if x not in rules.terminal_actions]
                if not raises:
                    break
                last = rng.choice(raises[: max(1, len(raises) // 2)])
                history.append(last)
            pid = len(history) % 2
            hand = rng.choice(hands[pid])
            probs = policy.action_probs(InfoSet(pid=pid, hand=tuple(hand), history=tuple(history)))
            tests.append({"pid": pid, "hand": list(hand), "history": history, "probs": {str(k): v for k, v in probs.items()}})
        Path(a.tests).write_text(json.dumps(tests), encoding="utf-8")
        print(f"wrote {len(tests)} test vectors to {a.tests}")


if __name__ == "__main__":
    main()
