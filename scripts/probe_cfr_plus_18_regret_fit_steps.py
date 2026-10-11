#!/usr/bin/env python3
"""Probe how many regret-fit steps one iteration needs, on CPU, from a live checkpoint.

Loads a neural recipe ablation checkpoint, generates one iteration's regret
targets (traversal plus aggregate-then-clip, exactly as training does), then
refits the regret network from the identical starting state with different
step counts. For each step count it reports, per player:

- fit error at the sets visited this iteration (the targets a table would store);
- drift at sets NOT visited this iteration (a table would leave them unchanged),
  as reach-weighted total variation between the regret-matched policies before
  and after the fit;
- a signed measure: at every set, whether the fit moved the policy towards the
  policy a perfect table would hold in expectation after this iteration,
  RM(relu(relu(N0) + p_visit * g_exact)), where g_exact is the exact conditional
  advantage under the current policy and p_visit the chance the set is visited
  in this iteration's K roots. Reported as the share of the distance closed,
  next to what a table achieves on the same iteration.

Nothing is written back to the run; the checkpoint is only read.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.algo.resolve_dense import blueprint_continuation, truth_tables


def regret_match(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    positive = torch.relu(values) * mask
    total = positive.sum(dim=-1, keepdim=True)
    uniform = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.where(total > 0, positive / total.clamp_min(1e-12), uniform)


def generate_targets(trainer: DeepCFRPlusTrainer, pid: int, roots: int) -> None:
    buffer = trainer.regret_buffers[pid]
    buffer.clear()
    trainer.regret_validation_buffers[pid].clear()
    if trainer._gpu_traverser is None:
        trainer._gpu_traverser = GPUDeepCFRPlusTraverser(trainer)
    remaining = roots
    while remaining > 0:
        batch = min(trainer.traversal_batch_size, remaining)
        trainer._gpu_traverser.run_traversals(pid, batch)
        remaining -= batch
    raw = buffer.targets[:buffer.size].clone()
    trainer._aggregate_regret_targets(
        buffer, iteration=trainer.iteration, accumulation_mode=trainer.regret_accumulation_mode,
        reach_mode=trainer.regret_increment_reach_mode,
        clip_result=trainer.regret_target_mode == "aggregate_then_clip")
    return raw


def dense_policy(trainer: DeepCFRPlusTrainer):
    dense = trainer.current_policy_dense()
    dense.recompute_likelihoods()
    return dense


def reach_weights(dense, pid: int, joint: np.ndarray, *, opponent_reach: bool = True) -> np.ndarray:
    """Weight of player pid's infosets (hid, hand).

    joint[h, o] is the chance of dealing h to pid and o to the opponent (hand-type
    multiplicities and card removal included).
    With opponent_reach: own reach x sum over o of joint x opponent reach (on-policy).
    Without: own reach x chance only, the weighting a best responder faces, since it chooses its own reach.
    """
    own = dense.L_pid0 if pid == 0 else dense.L_pid1
    opp = dense.L_pid1 if pid == 0 else dense.L_pid0
    weights = own * ((opp if opponent_reach else np.ones_like(opp)) @ joint.T)
    actor = (dense.popcount & 1) == pid
    weights[~actor] = 0.0
    return weights / weights.sum()


def dense_raw_regrets(trainer: DeepCFRPlusTrainer, dense, pid: int) -> np.ndarray:
    """Raw regret-network outputs at every (hid, hand) where pid acts; zeros elsewhere."""
    hands = dense.hands
    n, k, rank_dim = len(hands), trainer.encoder.k, trainer.spec.ranks
    hand_features = trainer.encoder.encode_hands(hands, ())
    claim_bits = np.arange(k, dtype=np.int64)
    out = np.zeros(dense.S.shape, dtype=np.float32)
    hids_all = np.flatnonzero((dense.popcount & 1) == pid)
    with torch.inference_mode():
        for start in range(0, len(hids_all), 4096):
            hids = hids_all[start:start + 4096]
            bits = ((hids[:, None] >> claim_bits[None, :]) & 1).astype(np.float32)
            feats = np.empty((len(hids), n, trainer.encoder.input_dim), dtype=np.float32)
            feats[:] = hand_features[None]
            feats[:, :, rank_dim:rank_dim + k] = bits[:, None, :]
            values = trainer.regret_values_tensor(pid, torch.from_numpy(feats.reshape(-1, feats.shape[-1])))
            out[hids] = values.float().reshape(len(hids), n, -1).numpy()
    return out


def exact_advantage(dense, value: np.ndarray, truth: np.ndarray, joint: np.ndarray, pid: int):
    """Exact conditional advantage of every action at pid's sets under the dense policy, and per-root visit chance q."""
    h_count, n, a_dim = dense.S.shape
    opp_l = dense.L_pid1 if pid == 0 else dense.L_pid0
    adv = np.zeros((h_count, n, a_dim), dtype=np.float32)
    q = np.zeros((h_count, n))
    for hid in range(h_count):
        if (hid.bit_count() & 1) != pid:
            continue
        w = joint * opp_l[hid][None, :]  # [own hand, opponent hand]
        q[hid] = w.sum(axis=1)
        norm = w.sum(axis=1, keepdims=True)
        valid = norm[:, 0] > 0
        if not valid.any():
            continue
        omega = w / np.where(norm > 0, norm, 1.0)
        legal = dense.legal_mask[hid]
        qa = np.zeros((n, a_dim))
        last = hid.bit_length() - 1
        if hid and legal[0]:
            caller_wins = ~truth[last] if pid == 0 else (~truth[last]).T
            qa[:, 0] = (omega * caller_wins).sum(axis=1)
        for claim in range(last + 1, dense.k):
            child = value[hid | (1 << claim)]
            win = child if pid == 0 else (1.0 - child).T
            qa[:, claim + 1] = (omega * win).sum(axis=1)
        node = (dense.S[hid] * qa * legal).sum(axis=1, keepdims=True)
        a = 2.0 * (qa - node) * legal  # traversal payoffs are +1/-1, twice win-probability units
        a[~valid] = 0.0
        adv[hid] = a
    return adv, q


def rm_np(regret: np.ndarray, legal: np.ndarray) -> np.ndarray:
    positive = np.maximum(regret, 0.0) * legal
    total = positive.sum(axis=-1, keepdims=True)
    uniform = legal / np.maximum(legal.sum(axis=-1, keepdims=True), 1)
    return np.where(total > 0, positive / np.where(total > 0, total, 1.0), uniform)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--roots", type=int, nargs="+", default=[0, 16384],
                   help="roots per player; 0 means the checkpoint's own scheduled K")
    p.add_argument("--steps", type=int, nargs="+", default=[0, 12, 24, 48, 96, 192, 384])
    p.add_argument("--lrs", type=float, nargs="+", default=[1e-3])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1024])
    p.add_argument("--fit-seeds", type=int, default=2)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    trainer = DeepCFRPlusTrainer.load_checkpoint(args.checkpoint, device="cpu")
    trainer.iteration += 1  # targets are built as at the next iteration, as training does
    scheduled_k = int(round((512 + (16_384 - 512) * min(trainer.iteration, 20_000) / 20_000) / 64)) * 64
    start_nets = [copy.deepcopy(net.state_dict()) for net in trainer.regret_nets]
    start_opts = [copy.deepcopy(opt.state_dict()) for opt in trainer.regret_optimizers]

    before = dense_policy(trainer)
    hands = before.hands
    prior = np.array([adjustment_factor(trainer.spec, (), h) for h in hands])
    joint = prior[:, None] * np.array([[adjustment_factor(trainer.spec, h, o) for o in hands] for h in hands])
    joint /= joint.sum()
    truth = truth_tables(before)
    value = blueprint_continuation(before, truth)
    legal_all = before.legal_mask[:, None, :].astype(np.float32)
    exact = {}
    for pid in (0, 1):
        t0 = time.time()
        exact[pid] = (dense_raw_regrets(trainer, before, pid), *exact_advantage(before, value, truth, joint, pid))
        print(f"exact advantages for player {pid+1} in {time.time()-t0:.1f}s", flush=True)
    hand_rows = torch.as_tensor(trainer.encoder.encode_hands(hands, ())[:, :trainer.spec.ranks])
    bits = 2 ** torch.arange(trainer.encoder.k, dtype=torch.int64)
    rank_dim = trainer.spec.ranks

    results = {"checkpoint": str(args.checkpoint), "iteration": trainer.iteration,
               "scheduled_k": scheduled_k, "rows": []}
    for roots in args.roots:
        k = roots or scheduled_k
        torch.manual_seed(1000 + k)
        for pid in (0, 1):
            t0 = time.time()
            for net, state in zip(trainer.regret_nets, start_nets):
                net.load_state_dict(state)
            raw_rows = generate_targets(trainer, pid, k)
            buffer = trainer.regret_buffers[pid]
            n = buffer.size
            feats, targets, masks = buffer.features[:n], buffer.targets[:n], buffer.legal_masks[:n]
            unique, inverse, counts = torch.unique(feats, dim=0, return_inverse=True, return_counts=True)
            first = torch.zeros(len(unique), dtype=torch.long).scatter_(0, inverse, torch.arange(n))
            set_targets, set_masks = targets[first], masks[first].float()
            # Map visited sets to dense (hid, hand) to separate visited from unvisited sets.
            hid = (unique[:, rank_dim:rank_dim + trainer.encoder.k].round().long() * bits).sum(dim=1)
            hand = (unique[:, None, :rank_dim] - hand_rows[None]).abs().sum(dim=2).argmin(dim=1)
            visited = np.zeros(before.S.shape[:2], dtype=bool)
            visited[hid.numpy(), hand.numpy()] = True
            reach = reach_weights(before, pid, joint)
            own_reach = reach_weights(before, pid, joint, opponent_reach=False)
            raw0, adv, q = exact[pid]
            p_visit = 1.0 - (1.0 - q) ** k
            ideal = rm_np(np.maximum(np.maximum(raw0, 0.0) + p_visit[:, :, None] * adv, 0.0), legal_all)

            def tv_ideal(S):
                return 0.5 * np.abs(S - ideal).sum(axis=2)

            d_before = tv_ideal(before.S)
            table_S = before.S.copy()
            table_S[hid.numpy(), hand.numpy()] = regret_match(set_targets, set_masks).numpy()
            d_table = tv_ideal(table_S)
            # Validation: at sets visited often, the sampled increment (target - relu(old), before
            # clipping effects) should track the exact conditional advantage.
            many = counts >= 20
            with torch.inference_mode():
                start_pred = trainer.regret_values_tensor(pid, unique)
            # Mean per-visit increment before aggregation and clipping: unbiased for the exact advantage.
            raw_sum = torch.zeros_like(set_targets).index_add_(0, inverse, raw_rows)
            inc = (raw_sum / counts[:, None] - torch.relu(start_pred)) * set_masks
            ex = torch.from_numpy(adv[hid.numpy(), hand.numpy()]) * set_masks
            sel = many[:, None] & (set_masks > 0)
            x, y = inc[sel].double(), ex[sel].double()
            validation = {
                "sets_with_20_plus_visits": int(many.sum()),
                "increment_exact_corr": float(torch.corrcoef(torch.stack([x, y]))[0, 1]) if len(x) > 2 else None,
                "increment_mean_abs": float(x.abs().mean()) if len(x) else None,
                "exact_mean_abs": float(y.abs().mean()) if len(y) else None,
                "regression_slope": float((x * y).sum() / (y * y).sum()) if len(y) else None,
            }
            print("validation", json.dumps(validation), flush=True)
            results.setdefault("validation", []).append({"k": k, "player": pid + 1, **validation})
            with torch.inference_mode():
                pred0 = trainer.regret_values_tensor(pid, unique)
            print(f"K={k} player {pid+1}: {n} rows, {len(unique)} sets, targets in {time.time()-t0:.1f}s", flush=True)
            target_policy = regret_match(set_targets, set_masks)
            configs = [(0, args.lrs[0], args.batch_sizes[0], 0)] + [
                (steps, lr, batch, seed) for steps in args.steps if steps for lr in args.lrs
                for batch in args.batch_sizes for seed in range(args.fit_seeds)]
            for steps, lr, batch, seed in configs:
                if True:
                    trainer.regret_nets[pid].load_state_dict(start_nets[pid])
                    trainer.regret_optimizers[pid].load_state_dict(start_opts[pid])
                    for group in trainer.regret_optimizers[pid].param_groups:
                        group["lr"] = lr
                    trainer.regret_batch_size = batch
                    torch.manual_seed(7 + seed)
                    t1 = time.time()
                    trainer._train_model(trainer.regret_nets[pid], trainer.regret_optimizers[pid],
                                         buffer, steps, strategy_loss=False)
                    fit_s = time.time() - t1
                    with torch.inference_mode():
                        pred = trainer.regret_values_tensor(pid, unique)
                    err = ((pred - set_targets).square() * set_masks).sum(1) / set_masks.sum(1).clamp_min(1)
                    w = counts.double() / counts.sum()
                    rel = ((pred - set_targets).abs() * set_masks).sum(1) / (set_targets.abs() * set_masks).sum(1).clamp_min(1e-6)
                    tv_visited_sets = 0.5 * (regret_match(pred, set_masks) - target_policy).abs().sum(1)
                    after = dense_policy(trainer)
                    tv = 0.5 * np.abs(after.S - before.S).sum(axis=2)
                    actor = ((before.popcount & 1) == pid)[:, None] & np.ones_like(visited)
                    unvisited = actor & ~visited
                    scale = (set_targets.abs() * set_masks).sum(1).clamp_min(1e-6)
                    moved = ((pred - pred0).abs() * set_masks).sum(1) / scale
                    wd = w[:, None].float()
                    pooled_err = float(((pred - set_targets).abs() * set_masks * wd).sum() / (set_targets.abs() * set_masks * wd).sum())
                    pooled_moved = float(((pred - pred0).abs() * set_masks * wd).sum() / (set_targets.abs() * set_masks * wd).sum())
                    row = {
                        "k": k, "player": pid + 1, "steps": steps, "lr": lr, "batch": batch,
                        "fit_seed": seed, "fit_s": round(fit_s, 2),
                        "visited_relative_change_from_start_visit_weighted": float((moved.double() * w).sum()),
                        "visited_pooled_relative_error": pooled_err,
                        "visited_pooled_relative_change": pooled_moved,
                        "rows": n, "visited_sets": len(unique),
                        "visited_mse_visit_weighted": float((err.double() * w).sum()),
                        "visited_relative_abs_error_visit_weighted": float((rel.double() * w).sum()),
                        "visited_policy_tv_to_target_visit_weighted": float((tv_visited_sets.double() * w).sum()),
                        "visited_policy_tv_to_target_unweighted": float(tv_visited_sets.mean()),
                        "unvisited_policy_drift_reach_weighted": float((tv * reach)[unvisited].sum() / reach[unvisited].sum()),
                        "visited_policy_change_reach_weighted": float((tv * reach)[visited].sum() / max(reach[visited].sum(), 1e-30)),
                        "unvisited_reach_share": float(reach[unvisited].sum()),
                        "unvisited_policy_drift_own_reach_weighted": float((tv * own_reach)[unvisited].sum() / own_reach[unvisited].sum()),
                        "visited_policy_change_own_reach_weighted": float((tv * own_reach)[visited].sum() / max(own_reach[visited].sum(), 1e-30)),
                        "unvisited_own_reach_share": float(own_reach[unvisited].sum()),
                    }
                    d_after = tv_ideal(after.S)
                    vis_mask = actor & visited
                    for wname, wts in (("own", own_reach), ("onpolicy", reach)):
                        for sname, mask in (("visited", vis_mask), ("unvisited", unvisited)):
                            base = float((d_before * wts)[mask].sum())
                            row[f"{sname}_share_to_ideal_{wname}"] = (1 - float((d_after * wts)[mask].sum()) / base) if base > 0 else None
                            row[f"{sname}_table_share_to_ideal_{wname}"] = (1 - float((d_table * wts)[mask].sum()) / base) if base > 0 else None
                            row[f"{sname}_ideal_update_size_{wname}"] = base / max(float(wts[mask].sum()), 1e-30)
                    results["rows"].append(row)
                    print(json.dumps(row), flush=True)
            trainer.regret_nets[pid].load_state_dict(start_nets[pid])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
