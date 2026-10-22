"""Audit D8M Q as a third-claim B/J continuation predictor."""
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

from liars_poker.algo.action_value_baseline import action_value_model
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


@torch.inference_mode()
def continue_claim(engine: BatchedOpeningRollout, hand: torch.Tensor,
                   history: torch.Tensor, last: torch.Tensor,
                   max_claim: int) -> torch.Tensor:
    logits = engine.model[int(history[0].sum().item()) & 1](
        torch.cat((engine.hand_features[hand], history), dim=1))
    logits[:, 0] = -torch.inf
    logits[:, 1:].masked_fill_(
        (engine.claim_indices[None, :] <= last[:, None])
        | (engine.claim_indices[None, :] > max_claim), -torch.inf)
    probs = torch.softmax(logits[:, 1:], dim=1)
    return torch.multinomial(probs, 1).squeeze(1)


def metrics(predicted: np.ndarray, target: np.ndarray) -> dict:
    error = predicted - target
    return {"bias": float(error.mean()), "rmse": float(np.sqrt(np.mean(error**2))),
            "target_sd": float(target.std()),
            "correlation": float(np.corrcoef(predicted, target)[0, 1]),
            "prediction_range": [float(np.min(predicted)), float(np.max(predicted))]}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--leaves", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    device = torch.device("cuda")
    engine_b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    engine_j = BatchedOpeningRollout(str(args.blueprint), "cuda",
                                     opponent=str(args.j_policy))
    policy, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine_b.hands)
    sampled = pairs[rng.choice(len(pairs), size=args.leaves, p=weights)]
    h0 = sampled[:, 0].astype(np.uint8)
    h1 = sampled[:, 1].astype(np.uint8)
    opening = np.load(args.opening)
    choice = rng.random(args.leaves)
    c = (np.cumsum(opening[h0], axis=1) <= choice[:, None]).sum(axis=1).clip(0, 66)
    claims = np.zeros((args.leaves, 3), dtype=np.uint8)
    claims[:, 0] = c
    h0_t = torch.as_tensor(h0.astype(np.int64), device=device)
    h1_t = torch.as_tensor(h1.astype(np.int64), device=device)
    history = torch.zeros((args.leaves, 69), device=device)
    history.scatter_(1, torch.as_tensor(c, device=device)[:, None], 1)
    r = continue_claim(engine_b, h1_t, history, torch.as_tensor(c, device=device), 67)
    claims[:, 1] = r.cpu().numpy().astype(np.uint8)
    history.scatter_(1, r[:, None], 1)
    a = continue_claim(engine_b, h0_t, history, r, 68)
    claims[:, 2] = a.cpu().numpy().astype(np.uint8)
    history.scatter_(1, a[:, None], 1)

    payload = torch.load(args.q_model, map_location="cpu", weights_only=True)
    q = action_value_model(payload["input_dim"], payload["action_dim"],
                           payload["hidden_size"]).to(device).eval()
    q.load_state_dict(payload["state_dict"])
    inputs = torch.cat((engine_b.hand_features[h0_t], engine_b.hand_features[h1_t],
                        history), dim=1)
    q_values = q(inputs)
    policy_logits = engine_b.model[1](torch.cat((engine_b.hand_features[h1_t],
                                                history), dim=1))
    policy_logits[:, 1:].masked_fill_(engine_b.claim_indices[None, :] <= a[:, None],
                                      -torch.inf)
    policy_probs = torch.softmax(policy_logits, dim=1)
    predicted = -(q_values * policy_probs).sum(dim=1).cpu().numpy()

    results = {"leaves": args.leaves, "reps": args.reps,
               "prefix_claim_quantiles": np.quantile(claims[:, 2], [0, .5, .9, 1]).tolist(),
               "q_checkpoint": str(args.q_model)}
    for name, engine in (("B", engine_b), ("J", engine_j)):
        all_values = []
        for start in range(0, args.leaves, 512):
            stop = min(start + 512, args.leaves)
            hs0 = np.repeat(h0[start:stop], args.reps)
            hs1 = np.repeat(h1[start:stop], args.reps)
            cs = np.repeat(claims[start:stop], args.reps, axis=0)
            uniforms = rng.random((len(hs0), 69), dtype=np.float32)
            all_values.append(rollout_three_claim_prefix(
                engine, hs0, hs1, cs, uniforms).reshape(-1, args.reps).mean(axis=1))
        target = np.concatenate(all_values)
        results[name] = metrics(predicted, target)
        results[name]["constant_baseline_rmse"] = float(np.sqrt(
            np.mean((target - target.mean())**2)))
        results[name]["target_mean"] = float(target.mean())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
