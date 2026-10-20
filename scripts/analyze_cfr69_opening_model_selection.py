"""Compare fitted and direct empirical opening selection on held-out rollouts."""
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


def run(args):
    observed = np.load(args.data / "values.npy", mmap_mode="r")
    prediction = np.load(args.model / "predicted_values.npy", mmap_mode="r")
    model_info = json.loads((args.model / "summary.json").read_text(encoding="utf-8"))
    first = model_info["train_replicates"]
    _, spec = load_policy(str(args.base))
    hands = tuple(possible_starting_hands(spec))
    n, claims = len(hands), observed.shape[2]
    prior = np.asarray([adjustment_factor(spec, (), h) for h in hands])
    chance = np.asarray([[prior[i] * adjustment_factor(spec, hands[i], hands[j])
                          for j in range(n)] for i in range(n)])
    chance /= chance.sum()
    marginal = chance.sum(axis=1)
    blueprint = np.asarray(np.load(args.policies)["B"], dtype=np.float64)
    fitted = np.einsum("ahb,hb->ha", prediction[:, :, :, 0], chance,
                       optimize=True) / marginal[:, None]
    empirical = np.asarray(observed[:, :first, :, 0], dtype=np.float64).mean(axis=1)
    def pure(q):
        row = np.zeros((n, claims), dtype=np.float64)
        row[np.arange(n), np.argmax(q, axis=1)] = 1.0
        return row
    policies = {"B": blueprint, "S_fitted": pure(fitted),
                "S_empirical": pure(empirical),
                "S_blend": pure(0.5 * fitted + 0.5 * empirical)}
    records = []
    for rep in range(first, observed.shape[1]):
        y = np.asarray(observed[:, rep, :, 0], dtype=np.float64)
        records.append({name: float(np.sum(marginal[:, None] * row * y))
                        for name, row in policies.items()})
    report = {"train_replicates_per_hand": first,
              "heldout_replicates_per_hand": len(records), "arms": {}}
    for name, row in policies.items():
        delta = np.asarray([r[name] - r["B"] for r in records])
        mean = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        report["arms"][name] = {
            "heldout_signed_delta_vs_B": mean,
            "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "total_variation_from_B": float(0.5 * np.sum(
                marginal[:, None] * np.abs(row - blueprint))),
        }
    report["fitted_vs_empirical_same_claim_fraction"] = float(np.mean(
        np.argmax(policies["S_fitted"], axis=1) ==
        np.argmax(policies["S_empirical"], axis=1)))
    fitted_minus_empirical = np.asarray([
        r["S_fitted"] - r["S_empirical"] for r in records])
    difference = float(fitted_minus_empirical.mean())
    se = float(fitted_minus_empirical.std(ddof=1) /
               np.sqrt(len(fitted_minus_empirical)))
    report["fitted_minus_empirical_heldout_signed"] = {
        "mean": difference,
        "ci95": [difference - 1.96 * se, difference + 1.96 * se],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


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
