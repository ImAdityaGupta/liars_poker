"""Train a small multi-option value model for three-claim B/J continuations."""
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

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


class MultiOptionValue(torch.nn.Module):
    def __init__(self, input_dim: int = 81, width: int = 256, options: int = 2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(),
            torch.nn.Linear(width, options), torch.nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.inference_mode()
def _conditional_raise(engine: BatchedOpeningRollout, hand: torch.Tensor,
                       history: torch.Tensor, last: torch.Tensor,
                       max_claim: int) -> torch.Tensor:
    actor = int(history[0].sum().item()) & 1
    features = torch.cat((engine.hand_features[hand], history), dim=1)
    logits = engine.model[actor](features)
    logits[:, 0] = -torch.inf
    logits[:, 1:].masked_fill_(
        (engine.claim_indices[None, :] <= last[:, None])
        | (engine.claim_indices[None, :] > max_claim), -torch.inf)
    return torch.multinomial(torch.softmax(logits[:, 1:], dim=1), 1).squeeze(1)


@torch.inference_mode()
def sample_leaves(engine: BatchedOpeningRollout, opening: np.ndarray,
                  pairs: np.ndarray, weights: np.ndarray, count: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
    h0, h1 = sampled[:, 0].astype(np.uint8), sampled[:, 1].astype(np.uint8)
    c = (np.cumsum(opening[h0], axis=1) <= rng.random(count)[:, None]).sum(axis=1)
    c = np.minimum(c, 66).astype(np.uint8)
    h0_t = torch.as_tensor(h0.astype(np.int64), device=engine.device)
    h1_t = torch.as_tensor(h1.astype(np.int64), device=engine.device)
    history = torch.zeros((count, engine.n_claims), device=engine.device)
    c_t = torch.as_tensor(c.astype(np.int64), device=engine.device)
    history.scatter_(1, c_t[:, None], 1)
    r_t = _conditional_raise(engine, h1_t, history, c_t, 67)
    r = r_t.cpu().numpy().astype(np.uint8)
    # Broaden one quarter of P2 replies beyond B's most likely raises.
    broader = rng.random(count) < .25
    r[broader] = (c[broader] + 1 + np.floor(
        rng.random(broader.sum()) * (67 - c[broader]))).astype(np.uint8)
    r_t = torch.as_tensor(r.astype(np.int64), device=engine.device)
    history.scatter_(1, r_t[:, None], 1)
    a_t = _conditional_raise(engine, h0_t, history, r_t, 68)
    a = a_t.cpu().numpy().astype(np.uint8)
    # Expand P1's second-action coverage, including actions B rarely chooses.
    broader = rng.random(count) < .5
    a[broader] = (r[broader] + 1 + np.floor(
        rng.random(broader.sum()) * (68 - r[broader]))).astype(np.uint8)
    claims = np.stack((c, r, a), axis=1)
    features = np.concatenate((
        engine.hand_features[h0_t].cpu().numpy(),
        engine.hand_features[h1_t].cpu().numpy(),
        np.eye(engine.n_claims, dtype=np.float32)[claims].sum(axis=1),
    ), axis=1).astype(np.float32)
    return h0, h1, claims, features


def rollout_labels(engines: list[BatchedOpeningRollout], h0: np.ndarray,
                   h1: np.ndarray, claims: np.ndarray, reps: int,
                   batch: int, rng: np.random.Generator) -> np.ndarray:
    result = np.empty((len(h0), len(engines)), dtype=np.float32)
    for at in range(0, len(h0), batch):
        stop = min(at + batch, len(h0))
        hs0, hs1 = np.repeat(h0[at:stop], reps), np.repeat(h1[at:stop], reps)
        cs = np.repeat(claims[at:stop], reps, axis=0)
        uniforms = rng.random((len(hs0), engines[0].n_claims), dtype=np.float32)
        for option, engine in enumerate(engines):
            values = rollout_three_claim_prefix(engine, hs0, hs1, cs, uniforms)
            result[at:stop, option] = values.reshape(-1, reps).mean(axis=1)
    return result


def summarize(pred: np.ndarray, target: np.ndarray, claims: np.ndarray) -> dict:
    result = {}
    for option, name in enumerate(("B", "J")):
        result[name] = {}
        for bin_name, mask in (("all", np.ones(len(claims), dtype=bool)),
                               ("third_claim_0_19", claims[:, 2] < 20),
                               ("third_claim_20_39", (claims[:, 2] >= 20) & (claims[:, 2] < 40)),
                               ("third_claim_40_plus", claims[:, 2] >= 40)):
            if not mask.any():
                continue
            error = pred[mask, option] - target[mask, option]
            values = target[mask, option]
            result[name][bin_name] = {
                "count": int(mask.sum()), "bias": float(error.mean()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "constant_mean_rmse": float(values.std()),
                "correlation": float(np.corrcoef(pred[mask, option], values)[0, 1]),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-leaves", type=int, default=32768)
    parser.add_argument("--val-leaves", type=int, default=4096)
    parser.add_argument("--train-reps", type=int, default=8)
    parser.add_argument("--val-reps", type=int, default=64)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--exact-truth-feature", action="store_true",
                        help="Append the exact truth of the latest claim for this deal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(173)
    rng = np.random.default_rng(173)
    validation_rng = np.random.default_rng(174)
    args.output.mkdir(parents=True, exist_ok=True)
    engine_b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    engine_j = BatchedOpeningRollout(str(args.blueprint), "cuda",
                                     opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine_b.hands)
    opening = np.load(args.opening)
    started = time.perf_counter()
    h0, h1, claims, features = sample_leaves(engine_b, opening, pairs, weights,
                                              args.train_leaves, rng)
    labels = rollout_labels([engine_b, engine_j], h0, h1, claims,
                            args.train_reps, 2048, rng)
    train_data_seconds = time.perf_counter() - started
    torch.manual_seed(174)
    h0v, h1v, claims_v, features_v = sample_leaves(
        engine_b, opening, pairs, weights, args.val_leaves, validation_rng)
    labels_v = rollout_labels([engine_b, engine_j], h0v, h1v, claims_v,
                              args.val_reps, 512, validation_rng)
    if args.exact_truth_feature:
        truth = engine_b.truth.cpu().numpy()
        features = np.column_stack((features,
            truth[claims[:, 2], h0, h1].astype(np.float32)))
        features_v = np.column_stack((features_v,
            truth[claims_v[:, 2], h0v, h1v].astype(np.float32)))
    validation_data_seconds = time.perf_counter() - started - train_data_seconds
    model = MultiOptionValue(features.shape[1]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    x = torch.as_tensor(features, device="cuda")
    y = torch.as_tensor(labels, device="cuda")
    xv = torch.as_tensor(features_v, device="cuda")
    training_started = time.perf_counter()
    logs = []
    for step in range(1, args.steps + 1):
        ids = torch.randint(len(x), (2048,), device="cuda")
        prediction = model(x[ids])
        loss = torch.mean((prediction - y[ids])**2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1, 50, 100, 200, 400, args.steps):
            model.eval()
            with torch.inference_mode():
                mse = torch.mean((model(xv) - torch.as_tensor(labels_v, device="cuda"))**2)
            logs.append({"step": step, "train_mse": float(loss.detach()),
                         "val_mse": float(mse)})
            model.train()
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - training_started
    model.eval()
    with torch.inference_mode():
        pred_v = model(xv).cpu().numpy()
    summary = {"train_leaves": args.train_leaves, "val_leaves": args.val_leaves,
               "exact_truth_feature": args.exact_truth_feature,
               "train_reps": args.train_reps, "val_reps": args.val_reps,
               "train_data_seconds": train_data_seconds,
               "validation_data_seconds": validation_data_seconds,
               "fit_seconds": fit_seconds, "fit_log": logs,
               "held_out": summarize(pred_v, labels_v, claims_v)}
    torch.save({"state_dict": model.state_dict(), "input_dim": features.shape[1],
                "options": ("B", "J"), "width": 256}, args.output / "value_model.pt")
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2),
                                               encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
