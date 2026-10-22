"""Batched P1 external-sampling traversal through three claims; speed pilot."""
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


@torch.inference_mode()
def run_batch(engine: BatchedOpeningRollout, opening: torch.Tensor,
              pairs: np.ndarray, pair_weights: np.ndarray,
              value_model: MultiOptionValue, count: int,
              seed: int, value_batch: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = engine.device
    k = engine.n_claims
    t0 = now()
    pair = pairs[rng.choice(len(pairs), size=count, p=pair_weights)]
    h0 = torch.as_tensor(pair[:, 0].astype(np.int64), device=device)
    h1 = torch.as_tensor(pair[:, 1].astype(np.int64), device=device)
    root_h0 = h0[:, None].expand(-1, k).reshape(-1)
    root_h1 = h1[:, None].expand(-1, k).reshape(-1)
    c = torch.arange(k, device=device).repeat(count)
    hist1 = torch.nn.functional.one_hot(c, k).float()
    t1 = now()

    # P2 samples its first reply from B, exactly as in the first scalar pass.
    p2_logits = engine.model[1](torch.cat((engine.hand_features[root_h1], hist1), dim=1))
    p2_logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= c[:, None], -torch.inf)
    p2_probs = torch.softmax(p2_logits, dim=1)
    sampled_reply = torch.multinomial(p2_probs, 1).squeeze(1)
    called = sampled_reply == 0
    root_values = torch.empty(count * k, device=device)
    call_truth = engine.truth[c, root_h0, root_h1]
    root_values[called] = torch.where(call_truth[called], 1.0, -1.0)
    t2 = now()

    # P1 expands CALL and every legal second claim at each continuing root.
    active = torch.nonzero(~called).squeeze(1)
    ra, h0a, h1a, ca = sampled_reply[active] - 1, root_h0[active], root_h1[active], c[active]
    hist2 = hist1[active].clone()
    hist2.scatter_(1, ra[:, None], 1)
    p1_logits = engine.model[0](torch.cat((engine.hand_features[h0a], hist2), dim=1))
    legal_raise = engine.claim_indices[None, :] > ra[:, None]
    p1_logits[:, 1:].masked_fill_(~legal_raise, -torch.inf)
    p1_probs = torch.softmax(p1_logits, dim=1)
    truth_r = engine.truth[ra, h0a, h1a]
    action_values = torch.zeros_like(p1_probs)
    action_values[:, 0] = torch.where(truth_r, -1.0, 1.0)
    t3 = now()

    # Flatten all legal third claims for one large value-model inference pass.
    rows, as_ = torch.nonzero(legal_raise, as_tuple=True)
    output = torch.empty(len(rows), device=device)
    for at in range(0, len(rows), value_batch):
        stop = min(at + value_batch, len(rows))
        rr, aa = rows[at:stop], as_[at:stop]
        hist3 = hist2[rr].clone()
        hist3.scatter_(1, aa[:, None], 1)
        features = torch.cat((engine.hand_features[h0a[rr]],
                              engine.hand_features[h1a[rr]], hist3), dim=1)
        options = value_model(features)
        option = torch.randint(3, (len(rr),), device=device)
        truth_a = engine.truth[aa, h0a[rr], h1a[rr]]
        call_value = torch.where(truth_a, 1.0, -1.0)
        output[at:stop] = torch.where(option == 2, call_value,
                                      options.gather(1, option.clamp_max(1)[:, None]).squeeze(1))
    action_values[rows, as_ + 1] = output
    t4 = now()

    p1_node_value = (p1_probs * action_values).sum(dim=1)
    regret_increments = (action_values - p1_node_value[:, None])
    regret_increments[:, 1:] *= legal_raise
    response_public = ca * (2 * k - ca - 1) // 2 + (ra - ca - 1)
    response_row = response_public * len(engine.hands) + h0a
    regret_sum = torch.zeros((k * (k - 1) // 2 * len(engine.hands), k + 1), device=device)
    regret_sum.index_add_(0, response_row, regret_increments)
    response_regrets = regret_sum.clamp_min_(0)
    root_values[active] = p1_node_value
    root_values = root_values.reshape(count, k)
    root_probs = opening[h0]
    root_mean = (root_values * root_probs).sum(dim=1)
    opening_delta = root_values - root_mean[:, None]
    opening_sum = torch.zeros((len(engine.hands), k), device=device)
    opening_sum.index_add_(0, h0, opening_delta)
    opening_regrets = opening_sum.clamp_min_(0)
    t5 = now()
    return {
        "roots": count, "response_infoset_visits": int(len(active)),
        "leaf_value_rows": int(len(rows)),
        "seconds": t5 - t0,
        "breakdown_seconds": {"deal_and_root": t1-t0, "p2_reply": t2-t1,
                              "p1_response": t3-t2, "leaf_network": t4-t3,
                              "regret_aggregation": t5-t4},
        "opening_regret_sum": float(opening_regrets.sum()),
        "response_regret_sum": float(response_regrets.sum()),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--value-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--value-batch", type=int, default=65536)
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, engine.hands)
    opening = torch.as_tensor(np.load(args.opening), device="cuda")
    payload = torch.load(args.value_model, map_location="cpu", weights_only=True)
    value_model = MultiOptionValue(payload["input_dim"], payload["width"],
                                   len(payload["options"])).cuda().eval()
    value_model.load_state_dict(payload["state_dict"])
    results = {"value_model": str(args.value_model), "measurements": []}
    for count in args.roots:
        torch.cuda.reset_peak_memory_stats()
        cases = [run_batch(engine, opening, pairs, weights, value_model,
                           count, seed=173 + repeat, value_batch=args.value_batch)
                 for repeat in range(3)]
        results["measurements"].append({"roots": count, "runs": cases,
                                         "median_roots_per_second": count / np.median(
                                             [case["seconds"] for case in cases])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
