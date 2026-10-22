"""Batched P2 external-sampling traversal through three claims; speed pilot."""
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
from scripts.train_cfr69_nested_leaf_values import MultiOptionValue


def now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def triple_index(k: int) -> torch.Tensor:
    lookup = np.full((k, k, k), -1, dtype=np.int32)
    counter = 0
    for c in range(k):
        for r in range(c + 1, k):
            for a in range(r + 1, k):
                lookup[c, r, a] = counter
                counter += 1
    return torch.as_tensor(lookup, device="cuda")


@torch.inference_mode()
def run_batch(engine: BatchedOpeningRollout, opening: torch.Tensor,
              pairs: np.ndarray, pair_weights: np.ndarray,
              value_model: MultiOptionValue, lookup: torch.Tensor,
              count: int, seed: int, value_batch: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = engine.device
    k = engine.n_claims
    t0 = now()
    pair = pairs[rng.choice(len(pairs), size=count, p=pair_weights)]
    h0 = torch.as_tensor(pair[:, 0].astype(np.int64), device=device)
    h1 = torch.as_tensor(pair[:, 1].astype(np.int64), device=device)
    c = torch.multinomial(opening[h0], 1).squeeze(1)
    hist1 = torch.nn.functional.one_hot(c, k).float()
    t1 = now()

    # P2 expands CALL and every legal raise after sampled P1 opening.
    p2_logits = engine.model[1](torch.cat((engine.hand_features[h1], hist1), dim=1))
    legal = engine.claim_indices[None, :] > c[:, None]
    p2_logits[:, 1:].masked_fill_(~legal, -torch.inf)
    p2_probs = torch.softmax(p2_logits, dim=1)
    p2_action_values = torch.zeros_like(p2_probs)
    truth_c = engine.truth[c, h0, h1]
    p2_action_values[:, 0] = torch.where(truth_c, -1.0, 1.0)
    rows, rs = torch.nonzero(legal, as_tuple=True)
    cr, rr, h0r, h1r = c[rows], rs, h0[rows], h1[rows]
    hist2 = hist1[rows].clone()
    hist2.scatter_(1, rr[:, None], 1)
    t2 = now()

    # P1 samples its response from B.
    p1_logits = engine.model[0](torch.cat((engine.hand_features[h0r], hist2), dim=1))
    p1_logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= rr[:, None], -torch.inf)
    p1_probs = torch.softmax(p1_logits, dim=1)
    reply = torch.multinomial(p1_probs, 1).squeeze(1)
    p1_called = reply == 0
    raise_value = torch.empty(len(rows), device=device)
    truth_r = engine.truth[rr, h0r, h1r]
    # P1 calls a true P2 claim: P2 wins.
    raise_value[p1_called] = torch.where(truth_r[p1_called], 1.0, -1.0)
    t3 = now()

    # P2 expands its B/J/Call continuation menu after a continuing P1 raise.
    active = torch.nonzero(~p1_called).squeeze(1)
    aa = reply[active] - 1
    features = torch.cat((engine.hand_features[h0r[active]],
                          engine.hand_features[h1r[active]], hist2[active]), dim=1)
    features[:, 12:].scatter_(1, aa[:, None], 1)
    predicted = torch.empty((len(active), 2), device=device)
    for at in range(0, len(active), value_batch):
        stop = min(at + value_batch, len(active))
        predicted[at:stop] = value_model(features[at:stop])
    truth_a = engine.truth[aa, h0r[active], h1r[active]]
    p1_call_value = torch.where(truth_a, 1.0, -1.0)
    menu_values = torch.column_stack((-predicted[:, 0], -predicted[:, 1],
                                      -p1_call_value))
    menu_mean = menu_values.mean(dim=1)
    public = lookup[cr[active], rr[active], aa]
    menu_row = public.long() * len(engine.hands) + h1r[active]
    menu_sum = torch.zeros((int((k * (k-1) * (k-2)) // 6) * len(engine.hands), 3),
                           device=device)
    menu_sum.index_add_(0, menu_row, menu_values - menu_mean[:, None])
    menu_regrets = menu_sum.clamp_min_(0)
    raise_value[active] = menu_mean
    p2_action_values[rows, rr + 1] = raise_value
    t4 = now()

    p2_mean = (p2_probs * p2_action_values).sum(dim=1)
    p2_delta = (p2_action_values - p2_mean[:, None])
    p2_delta[:, 1:] *= legal
    first_row = c * len(engine.hands) + h1
    first_sum = torch.zeros((k * len(engine.hands), k + 1), device=device)
    first_sum.index_add_(0, first_row, p2_delta)
    first_regrets = first_sum.clamp_min_(0)
    t5 = now()
    return {
        "roots": count, "first_raise_edges": int(len(rows)),
        "continuing_menu_nodes": int(len(active)),
        "seconds": t5-t0,
        "breakdown_seconds": {"deal_and_opening": t1-t0,
                              "p2_first_expansion": t2-t1,
                              "p1_response_sampling": t3-t2,
                              "menu_model_and_update": t4-t3,
                              "first_regret_aggregation": t5-t4},
        "p2_first_regret_sum": float(first_regrets.sum()),
        "p2_menu_regret_sum": float(menu_regrets.sum()),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--value-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--value-batch", type=int, default=65536)
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine.hands)
    opening = torch.as_tensor(np.load(args.opening), device="cuda")
    payload = torch.load(args.value_model, map_location="cpu", weights_only=True)
    model = MultiOptionValue(payload["input_dim"], payload["width"],
                             len(payload["options"])).cuda().eval()
    model.load_state_dict(payload["state_dict"])
    lookup = triple_index(engine.n_claims)
    results = {"value_model": str(args.value_model), "measurements": []}
    for count in args.roots:
        torch.cuda.reset_peak_memory_stats()
        cases = [run_batch(engine, opening, pairs, weights, model, lookup,
                           count, seed=209 + repeat, value_batch=args.value_batch)
                 for repeat in range(3)]
        results["measurements"].append({"roots": count, "runs": cases,
                                         "median_roots_per_second": count / np.median(
                                             [case["seconds"] for case in cases])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
