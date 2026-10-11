#!/usr/bin/env python3
"""Check exact conditional advantages against heavily sampled increments at well-visited sets."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.resolve_dense import blueprint_continuation, truth_tables
from probe_cfr_plus_18_regret_fit_steps import dense_policy, exact_advantage, generate_targets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--roots", type=int, default=65536)
    p.add_argument("--pid", type=int, default=0)
    p.add_argument("--no-call-averaging", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(16)
    trainer = DeepCFRPlusTrainer.load_checkpoint(args.checkpoint, device="cpu")
    trainer.iteration += 1
    if args.no_call_averaging:
        trainer.call_averaging = False
    before = dense_policy(trainer)
    hands = before.hands
    prior = np.array([adjustment_factor(trainer.spec, (), h) for h in hands])
    joint = prior[:, None] * np.array([[adjustment_factor(trainer.spec, h, o) for o in hands] for h in hands])
    joint /= joint.sum()
    truth = truth_tables(before)
    value = blueprint_continuation(before, truth)
    adv, q = exact_advantage(before, value, truth, joint, args.pid)
    torch.manual_seed(5)
    generate_targets(trainer, args.pid, args.roots)
    buf = trainer.regret_buffers[args.pid]
    n = buf.size
    feats, targets, masks = buf.features[:n], buf.targets[:n], buf.legal_masks[:n]
    rank_dim, k = trainer.spec.ranks, trainer.encoder.k
    bits = 2 ** torch.arange(k, dtype=torch.int64)
    hid = (feats[:, rank_dim:rank_dim + k].round().long() * bits).sum(1)
    hand_rows = torch.as_tensor(trainer.encoder.encode_hands(hands, ())[:, :rank_dim])
    hand = (feats[:, None, :rank_dim] - hand_rows[None]).abs().sum(2).argmin(1)
    with torch.inference_mode():
        old = torch.relu(trainer.regret_values_tensor(args.pid, feats))
    inc = (targets - old) * masks  # aggregated target minus relu(old): mean increment (if unclipped)
    # Show the most-visited sets: root sets for player 1, first decisions for player 2.
    keys = hid * 100 + hand
    uniq, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    order = torch.argsort(counts, descending=True)[:6]
    for idx in order.tolist():
        row = int((inverse == idx).nonzero()[0])
        h, hd = int(hid[row]), int(hand[row])
        legal = before.legal_mask[h]
        cols = np.flatnonzero(legal)[:8]
        print(f"hid={h} hand={hands[hd]} visits={int(counts[idx])} q={q[h, hd]:.4g}")
        print("  sampled inc:", np.round(inc[row].numpy()[cols], 4))
        print("  exact adv:  ", np.round(adv[h, hd][cols], 4))
        print("  target:     ", np.round(targets[row].numpy()[cols], 4), " old:", np.round(old[row].numpy()[cols], 4))
        print("  policy:     ", np.round(before.S[h, hd][cols], 4))


if __name__ == "__main__":
    main()
