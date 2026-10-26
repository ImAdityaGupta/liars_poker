"""Paired whole-game replay of P1 early policies and a hidden continuation menu.

P2 plays a saved first-reply table and B thereafter. At the three-claim cut,
P1 chooses B, J, always Call, or a frozen receding depth-one responder using
only its own hand and the public history. CALL probabilities are integrated;
continuing claims are sampled on common deals and draws for both policies.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from liars_poker.infoset import CALL


@torch.inference_mode()
def suffix(engine: BatchedOpeningRollout, h0: np.ndarray, h1: np.ndarray,
           triples: np.ndarray, draws: np.ndarray, option: int) -> np.ndarray:
    device = engine.device
    own = torch.as_tensor(h0.astype(np.int64), device=device)
    other = torch.as_tensor(h1.astype(np.int64), device=device)
    claims = torch.as_tensor(triples.astype(np.int64), device=device)
    history = torch.zeros((len(h0), engine.n_claims), device=device)
    history.scatter_(1, claims, 1.0)
    last = claims[:, 2]
    uniform = torch.as_tensor(draws, device=device, dtype=torch.float32)
    active = torch.arange(len(h0), device=device)
    mass = torch.ones(len(h0), device=device)
    result = torch.zeros(len(h0), device=device)
    for depth in range(3, engine.n_claims):
        if not len(active):
            break
        actor = depth & 1
        hand = other if actor else own
        responding = actor == 0 and option in (2, 3)
        if responding:
            choices = (torch.full_like(last, CALL) if option == 2 else
                       engine._response_actions(history, last, hand, depth - 1, seat=0))
            call = (choices == CALL).float()
        else:
            features = torch.cat((engine.hand_features[hand], history), dim=1)
            logits = engine.model[actor](features)
            legal = engine.claim_indices[None, :] > last[:, None]
            logits[:, 1:].masked_fill_(~legal, -torch.inf)
            probs = torch.softmax(logits, dim=1)
            call = probs[:, 0]
        true = engine.truth[last, own, other]
        sign = torch.where(true, 1.0, -1.0)
        if actor == 0:
            sign = -sign
        result[active] += mass * call * sign
        mass *= 1.0 - call
        keep = (mass >= 1e-12) & (last < engine.n_claims - 1)
        if not bool(keep.any()):
            break
        if responding:
            next_claim = choices[keep]
        else:
            raised = probs[keep, 1:]
            threshold = uniform[active[keep], depth] * raised.sum(dim=1)
            next_claim = (torch.cumsum(raised, dim=1) <= threshold[:, None]
                          ).sum(dim=1).clamp_max(engine.n_claims - 1)
        active = active[keep]
        own, other = own[keep], other[keep]
        history = history[keep]
        history.scatter_(1, next_claim[:, None], 1.0)
        last, mass = next_claim, mass[keep]
    return result.cpu().numpy()


def score(policy: dict, h0: np.ndarray, h1: np.ndarray, draws: np.ndarray,
          first: np.ndarray, lookup: np.ndarray, engines: list[BatchedOpeningRollout],
          truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(h0)
    c = policy["opening"][h0].astype(np.int64)
    row = first[c, h1]
    pcall = row[:, 0]
    result = pcall * np.where(truth[c, h0, h1], 1.0, -1.0)
    counts = np.zeros(4, dtype=np.int64)
    alive = np.flatnonzero(1.0 - pcall >= 1e-12)
    if not len(alive):
        return result, counts
    raised = row[alive, 1:]
    threshold = draws[alive, 0] * raised.sum(axis=1)
    r = (np.cumsum(raised, axis=1) <= threshold[:, None]).sum(axis=1).clip(0, len(first)-1)
    if np.any(r <= c[alive]):
        raise AssertionError("P2 selected an illegal first raise")
    a = policy["response"][c[alive], r, h0[alive]].astype(np.int64)
    called = a == CALL
    call_ids = alive[called]
    result[call_ids] += (1.0 - pcall[call_ids]) * np.where(
        truth[r[called], h0[call_ids], h1[call_ids]], -1.0, 1.0)
    active = alive[~called]
    if not len(active):
        return result, counts
    r_active, a_active = r[~called], a[~called]
    if np.any(a_active <= r_active):
        raise AssertionError("P1 selected an illegal first response")
    choices = (policy["menu"][lookup[c[active], r_active, a_active], h0[active]]
               if "menu" in policy else np.full(len(active), 3, dtype=np.uint8))
    if np.any(choices > 3):
        raise AssertionError("Unknown P1 continuation option")
    for option in range(4):
        mask = choices == option
        selected = active[mask]
        counts[option] = len(selected)
        if len(selected):
            values = suffix(engines[option], h0[selected], h1[selected],
                            np.column_stack((c[selected], r_active[mask], a_active[mask])
                            ).astype(np.uint8), draws[selected], option)
            result[selected] += (1.0 - pcall[selected]) * values
    return result, counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--d1-snapshot", type=Path, required=True)
    ap.add_argument("--b-snapshot", type=Path, required=True)
    ap.add_argument("--single-policy", type=Path, required=True)
    ap.add_argument("--menu-policy", type=Path, required=True)
    ap.add_argument("--games", type=int, default=262144)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    base = BatchedOpeningRollout(str(args.blueprint), "cuda")
    j = BatchedOpeningRollout(str(args.j_policy), "cuda", opponent=str(args.blueprint))
    d1_policy = FirstReplyBPolicy(args.blueprint, args.d1_snapshot, prefetch_histories=128)
    d1 = d1_policy.engine
    d1.responder = CustomBatchedBR(d1_policy, depth=1, cache_size=8000)
    d1.batch_responder = True
    d1.responder_history_batch_size = 32
    engines = [base, j, base, d1]
    single = dict(np.load(args.single_policy))
    menu = dict(np.load(args.menu_policy))
    first = np.load(args.b_snapshot / "p2_first.npy")
    lookup = np.full((base.n_claims,) * 3, -1, dtype=np.int32)
    for index, (c, r, a) in enumerate(combinations(range(base.n_claims), 3)):
        lookup[c, r, a] = index
    pairs, weights = deal_distribution(d1_policy.spec, base.hands)
    truth = base.truth.cpu().numpy()
    rng = np.random.default_rng(args.seed)
    old_returns, new_returns = [], []
    menu_counts = np.zeros(4, dtype=np.int64)
    for at in range(0, args.games, args.batch):
        count = min(args.batch, args.games - at)
        sample = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0, h1 = sample[:, 0].astype(np.uint8), sample[:, 1].astype(np.uint8)
        draws = rng.random((count, base.n_claims), dtype=np.float32)
        old, _ = score(single, h0, h1, draws, first, lookup, engines, truth)
        new, counts = score(menu, h0, h1, draws, first, lookup, engines, truth)
        old_returns.append(old)
        new_returns.append(new)
        menu_counts += counts
        if (at + count) % 16384 == 0:
            print(json.dumps({"games": at + count,
                              "seconds": time.perf_counter() - started}), flush=True)
    old, new = np.concatenate(old_returns), np.concatenate(new_returns)
    delta = -(new - old) / 2  # P2-win change: menu minus single option.
    def rate(values: np.ndarray) -> dict:
        p2 = float((1 - values.mean()) / 2)
        se = float(values.std(ddof=1) / (2 * np.sqrt(len(values))))
        return {"p2_win": p2, "ci95": [p2 - 1.96 * se, p2 + 1.96 * se]}
    change = float(delta.mean())
    change_se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    result = {"single_d1": rate(old), "full_menu": rate(new),
              "paired_p2_win_change": change,
              "paired_change_ci95": [change - 1.96 * change_se,
                                     change + 1.96 * change_se],
              "menu_leaf_counts": dict(zip(("B", "J", "Call", "D1(Q01)"),
                                           map(int, menu_counts))),
              "games": len(old), "seconds": time.perf_counter() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
