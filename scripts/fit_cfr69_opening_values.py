"""Fit opening continuation values from checkpointed complete-game rollouts.

The replicate split is fixed before fitting. Predict one signed payoff for each
opening claim, legal hand pair, and opponent continuation option.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.run_cfr69_late_resolve_pilot import deal_distribution


class ValueNet(nn.Module):
    def __init__(self, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(85, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1), nn.Tanh())

    def forward(self, x):
        return self.net(x).squeeze(-1)


def features(h0, h1, action, option, counts, truth):
    count = len(h0)
    x = np.zeros((count, 85), dtype=np.float32)
    x[:, :6] = counts[h0] / 4.0
    x[:, 6:12] = counts[h1] / 4.0
    x[np.arange(count), 12 + action] = 1.0
    x[np.arange(count), 81 + option] = 1.0
    x[:, 84] = truth[action, h0, h1]
    return x


def index_parts(indices, reps, actions=69, options=3):
    span = reps * actions * options
    h0 = indices // span
    rem = indices % span
    rep = rem // (actions * options)
    action = (rem // options) % actions
    option = rem % options
    return h0, rep, action, option


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    status = json.loads((args.data / "status.json").read_text(encoding="utf-8"))
    if status.get("status") != "complete":
        raise ValueError("Rollout collection is not complete")
    values = np.load(args.data / "values.npy", mmap_mode="r")
    opponents = np.load(args.data / "opponent_hands.npy", mmap_mode="r")
    n, reps, claims, options = values.shape
    if claims != 69 or options != 3 or reps < 8:
        raise ValueError("Unexpected opening rollout shape")
    train_reps = reps * 3 // 4
    val_reps = reps - train_reps
    policy, spec = load_policy(str(args.base))
    if status["policy_sha256"] != __import__(
        "scripts.collect_cfr69_opening_values", fromlist=["policy_hash"]
    ).policy_hash(args.base):
        raise ValueError("Policy hash mismatch")
    solver = BatchedLimitedBestResponse(policy, depth=1)
    if solver.n != n:
        raise ValueError("Hand count mismatch")
    counts = np.zeros((n, 6), dtype=np.float32)
    for i, hand in enumerate(solver.hands):
        for rank in hand:
            counts[i, rank - 1] += 1
    truth = np.asarray(solver.truth, dtype=np.float32)
    device = torch.device(args.device)
    model = ValueNet(args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best_loss = float("inf")
    train_size = n * train_reps * claims * options
    val_size = n * val_reps * claims * options
    train_target = np.asarray(values[:, :train_reps], dtype=np.float32)
    val_target = np.asarray(values[:, train_reps:], dtype=np.float32)
    constant = train_target.mean(axis=(0, 1, 2), keepdims=True)
    constant_val_mse = float(np.mean((val_target - constant) ** 2))
    start = time.perf_counter()
    logs = []
    for epoch in range(args.epochs):
        model.train()
        perm = rng.permutation(train_size)
        train_sum = 0.0
        for offset in range(0, train_size, args.batch):
            indices = perm[offset:offset + args.batch]
            h0, rep, action, option = index_parts(indices, train_reps)
            h1 = opponents[h0, rep].astype(np.int64)
            x = torch.from_numpy(features(h0, h1, action, option, counts, truth)).to(device)
            target = torch.from_numpy(train_target[h0, rep, action, option]).to(device)
            prediction = model(x)
            loss = torch.mean((prediction - target) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_sum += float(loss.item()) * len(indices)
        model.eval()
        val_sum = 0.0
        claim_error = np.zeros(claims, dtype=np.float64)
        claim_count = np.zeros(claims, dtype=np.int64)
        with torch.inference_mode():
            for offset in range(0, val_size, args.batch):
                indices = np.arange(offset, min(offset + args.batch, val_size), dtype=np.int64)
                h0, rep, action, option = index_parts(indices, val_reps)
                actual_rep = rep + train_reps
                h1 = opponents[h0, actual_rep].astype(np.int64)
                x = torch.from_numpy(features(h0, h1, action, option, counts, truth)).to(device)
                target = val_target[h0, rep, action, option]
                pred = model(x).cpu().numpy()
                error = (pred - target) ** 2
                val_sum += float(error.sum())
                np.add.at(claim_error, action, error)
                np.add.at(claim_count, action, 1)
        val_loss = val_sum / val_size
        entry = {"epoch": epoch + 1, "train_mse": train_sum / train_size,
                 "val_mse": val_loss, "seconds": time.perf_counter() - start}
        logs.append(entry)
        print(json.dumps(entry), flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), args.output / "model.pt")
            best_claim_error = (claim_error / claim_count).tolist()
    model.load_state_dict(torch.load(args.output / "model.pt", map_location=device,
                                     weights_only=True))
    model.eval()
    pairs, probability = deal_distribution(spec, solver.hands)
    prediction = np.lib.format.open_memmap(args.output / "predicted_values.npy",
                                           mode="w+", dtype=np.float32,
                                           shape=(claims, n, n, options))
    with torch.inference_mode():
        for action in range(claims):
            for offset in range(0, len(pairs), args.batch):
                segment = pairs[offset:offset + args.batch]
                h0, h1 = segment[:, 0], segment[:, 1]
                for option in range(options):
                    aa = np.full(len(segment), action, dtype=np.int64)
                    kk = np.full(len(segment), option, dtype=np.int64)
                    x = torch.from_numpy(features(h0, h1, aa, kk, counts, truth)).to(device)
                    prediction[action, h0, h1, option] = model(x).cpu().numpy()
        prediction.flush()
    summary = {"source": str(args.data), "base": str(args.base),
               "policy_sha256": status["policy_sha256"], "seed": args.seed,
               "train_replicates": train_reps, "validation_replicates": val_reps,
               "width": args.width, "epochs": args.epochs, "batch": args.batch,
               "logs": logs, "best_val_mse": best_loss,
               "constant_val_mse": constant_val_mse,
               "best_val_mse_by_opening_claim": best_claim_error,
               "seconds": time.perf_counter() - start,
               "legal_pair_count": len(pairs)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "best_val_mse": best_loss,
                      "seconds": summary["seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=604080)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.0003)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
