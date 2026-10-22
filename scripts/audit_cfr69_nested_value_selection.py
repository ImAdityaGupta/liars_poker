"""Stress-test value-model optimism after selecting a third claim."""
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

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.train_cfr69_nested_leaf_values import MultiOptionValue, sample_leaves, rollout_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--value-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261022)
    rng = np.random.default_rng(20261022)
    engine_b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    engine_j = BatchedOpeningRollout(str(args.blueprint), "cuda",
                                     opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine_b.hands)
    h0, h1, control_claims, _ = sample_leaves(
        engine_b, np.load(args.opening), pairs, weights, args.roots, rng)
    payload = torch.load(args.value_model, map_location="cpu", weights_only=True)
    model = MultiOptionValue(payload["input_dim"], payload["width"],
                             len(payload["options"])).cuda().eval()
    model.load_state_dict(payload["state_dict"])
    legal = np.arange(69)[None, :] > control_claims[:, 1, None]
    root_ids, action_ids = np.nonzero(legal)
    candidate_claims = control_claims[root_ids].copy()
    candidate_claims[:, 2] = action_ids.astype(np.uint8)
    hands0 = torch.as_tensor(h0[root_ids].astype(np.int64), device="cuda")
    hands1 = torch.as_tensor(h1[root_ids].astype(np.int64), device="cuda")
    features = np.concatenate((
        engine_b.hand_features[hands0].cpu().numpy(),
        engine_b.hand_features[hands1].cpu().numpy(),
        np.eye(69, dtype=np.float32)[candidate_claims].sum(axis=1),
    ), axis=1)
    with torch.inference_mode():
        predicted = model(torch.as_tensor(features, device="cuda")).cpu().numpy()
    call_value = np.where(engine_b.truth[
        torch.as_tensor(action_ids, device="cuda"), hands0, hands1].cpu().numpy(),
        1.0, -1.0)
    robust_prediction = np.minimum(np.minimum(predicted[:, 0], predicted[:, 1]), call_value)
    selected_indices = np.empty(args.roots, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(root_ids)) + 1, len(root_ids)]
    for root in range(args.roots):
        start, stop = starts[root:root+2]
        selected_indices[root] = start + np.argmax(robust_prediction[start:stop])
    chosen_claims = candidate_claims[selected_indices]
    selected_pred = robust_prediction[selected_indices]
    control_features = np.concatenate((
        engine_b.hand_features[torch.as_tensor(h0.astype(np.int64), device="cuda")].cpu().numpy(),
        engine_b.hand_features[torch.as_tensor(h1.astype(np.int64), device="cuda")].cpu().numpy(),
        np.eye(69, dtype=np.float32)[control_claims].sum(axis=1),
    ), axis=1)
    with torch.inference_mode():
        control_pred_bj = model(torch.as_tensor(control_features, device="cuda")).cpu().numpy()
    control_truth = engine_b.truth[
        torch.as_tensor(control_claims[:, 2].astype(np.int64), device="cuda"),
        torch.as_tensor(h0.astype(np.int64), device="cuda"),
        torch.as_tensor(h1.astype(np.int64), device="cuda")].cpu().numpy()
    control_pred = np.minimum(np.minimum(control_pred_bj[:, 0], control_pred_bj[:, 1]),
                              np.where(control_truth, 1.0, -1.0))
    selected_actual_bj = rollout_labels(
        [engine_b, engine_j], h0, h1, chosen_claims, args.reps, 512,
        np.random.default_rng(817))
    control_actual_bj = rollout_labels(
        [engine_b, engine_j], h0, h1, control_claims, args.reps, 512,
        np.random.default_rng(817))
    selected_actual = np.minimum(
        np.minimum(selected_actual_bj[:, 0], selected_actual_bj[:, 1]),
        call_value[selected_indices])
    control_actual = np.minimum(
        np.minimum(control_actual_bj[:, 0], control_actual_bj[:, 1]),
        np.where(control_truth, 1.0, -1.0))
    result = {"roots": args.roots, "reps": args.reps,
              "selection_uses_both_hands": True,
              "selected_predicted_mean": float(selected_pred.mean()),
              "selected_actual_mean": float(selected_actual.mean()),
              "selected_optimism": float((selected_pred - selected_actual).mean()),
              "control_predicted_mean": float(control_pred.mean()),
              "control_actual_mean": float(control_actual.mean()),
              "control_optimism": float((control_pred - control_actual).mean()),
              "selected_minus_control_actual": float(
                  (selected_actual - control_actual).mean()),
              "selected_action_changes": float(np.mean(
                  chosen_claims[:, 2] != control_claims[:, 2]))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
