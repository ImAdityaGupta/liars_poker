"""Measure independent-label noise on the saved 69-claim leaf validation set."""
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

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.train_cfr69_nested_leaf_values import MultiOptionValue, rollout_labels, sample_leaves
from liars_poker.serialization import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-leaves", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine_b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    engine_j = BatchedOpeningRollout(str(args.blueprint), "cuda", opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine_b.hands)
    rng = np.random.default_rng(174)
    torch.manual_seed(174)
    h0, h1, claims, features = sample_leaves(
        engine_b, np.load(args.opening), pairs, weights, args.val_leaves, rng)
    labels1 = rollout_labels([engine_b, engine_j], h0, h1, claims, args.reps, 512, rng)
    labels2 = rollout_labels([engine_b, engine_j], h0, h1, claims, args.reps, 512,
                             np.random.default_rng(175))
    labels3 = rollout_labels([engine_b, engine_j], h0, h1, claims, args.reps, 512,
                             np.random.default_rng(176))
    payload = torch.load(args.model, map_location="cpu", weights_only=True)
    model = MultiOptionValue(payload["input_dim"], payload["width"]).cuda().eval()
    model.load_state_dict(payload["state_dict"])
    with torch.inference_mode():
        pred = model(torch.as_tensor(features, device="cuda")).cpu().numpy()
    results = {}
    bins = (("all", np.ones(len(claims), dtype=bool)),
            ("third_claim_0_19", claims[:, 2] < 20),
            ("third_claim_20_39", (claims[:, 2] >= 20) & (claims[:, 2] < 40)),
            ("third_claim_40_plus", claims[:, 2] >= 40))
    for i, name in enumerate(("B", "J")):
        results[name] = {}
        for bin_name, mask in bins:
            a, b, c, p = (array[mask, i].astype(np.float64)
                          for array in (labels1, labels2, labels3, pred))
            noise_var = np.mean((a - b) ** 2) / 2
            observed_mse = np.mean((p - a) ** 2)
            results[name][bin_name] = {
                "count": int(mask.sum()),
                "independent_label_64_rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                "estimated_one_label_noise_sd": float(np.sqrt(noise_var)),
                "model_vs_first_label_rmse": float(np.sqrt(observed_mse)),
                "model_vs_independent_label_rmse": float(np.sqrt(np.mean((p - b) ** 2))),
                "model_vs_three_label_mean_rmse": float(np.sqrt(np.mean((p - (a + b + c) / 3) ** 2))),
                "estimated_model_vs_true_rmse": float(np.sqrt(max(0, observed_mse - noise_var))),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
