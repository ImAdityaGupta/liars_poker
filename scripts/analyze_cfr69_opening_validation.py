"""Paired held-out rollout checks for solved opening policies."""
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
from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.solve_cfr69_opening_game import opponent_reply


def run(args):
    model_info = json.loads((args.model / "summary.json").read_text(encoding="utf-8"))
    values = np.load(args.data / "values.npy", mmap_mode="r")
    opponents = np.load(args.data / "opponent_hands.npy", mmap_mode="r")
    predictions = np.load(args.model / "predicted_values.npy", mmap_mode="r")
    policy, spec = load_policy(str(args.base))
    hands = tuple(possible_starting_hands(spec))
    n = len(hands)
    prior = np.asarray([adjustment_factor(spec, (), hand) for hand in hands])
    weights = np.asarray([[prior[i] * adjustment_factor(spec, hands[i], hands[j])
                           for j in range(n)] for i in range(n)])
    chance = weights / weights.sum()
    marg = chance.sum(axis=1)
    arms = np.load(args.policies)
    replies = {name: opponent_reply(np.asarray(arms[name], dtype=np.float64),
                                     np.asarray(predictions), chance)
               for name in arms.files}
    claims = np.arange(values.shape[2])
    h0 = np.arange(n)[:, None]
    out = {"replicates": [], "arms": list(arms.files)}
    for rep in range(model_info["train_replicates"], values.shape[1]):
        h1 = np.asarray(opponents[:, rep], dtype=np.int64)
        record = {}
        for name in arms.files:
            row = np.asarray(arms[name], dtype=np.float64)
            reply = replies[name]
            for kind, option in (("snapshot", np.zeros((n, len(claims)), dtype=np.int64)),
                                 ("best_menu", reply[:, h1].T)):
                y = values[h0, rep, claims[None, :], option]
                record[f"{name}_{kind}"] = float(np.sum(marg[:, None] * row * y))
        out["replicates"].append(record)
    aggregate = {}
    for name in arms.files:
        aggregate[name] = {}
        for kind in ("snapshot", "best_menu"):
            key = f"{name}_{kind}"
            x = np.asarray([r[key] for r in out["replicates"]])
            b = np.asarray([r[f"B_{kind}"] for r in out["replicates"]])
            delta = x - b
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
            aggregate[name][kind] = {"mean": float(x.mean()),
                                     "paired_delta_vs_B": float(delta.mean()),
                                     "paired_ci95": [float(delta.mean() - 1.96 * se),
                                                     float(delta.mean() + 1.96 * se)]}
    out["summary"] = aggregate
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
