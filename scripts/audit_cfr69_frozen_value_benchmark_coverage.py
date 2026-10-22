"""Coverage audit of the frozen B/J continuation benchmark against real play.

Compares the benchmark's third-claim mix with the exact third-claim reach under M02's opening, B's first P2 reply and
M02's first response; splits each label into the exact immediate-call term and the sampled raise part; and describes
the complete action groups (P1 hands per root, sibling gaps against label noise). Read-only; writes
docs/data/cfr69_frozen_value_benchmark_coverage_20261022.json.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import claim_short, policy_rows

BENCH = ROOT / "artifacts/cfr69_frozen_value_benchmark_v1_20261022"
POLICIES = ROOT / "artifacts/cfr69_opening_rollout_bench_20261020"
M02 = ROOT / "artifacts/cfr69_nested_meta_20261021/solve_m02/snapshot_01000"
OUTPUT = ROOT / "docs/data/cfr69_frozen_value_benchmark_coverage_20261022.json"
FAMILIES = ("high card or pair", "two pair", "trips", "full house", "quads")
K = 69


def family(claims):
    return np.digitize(claims, [12, 27, 33, 63])


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(POLICIES / "base_policy"))
    j, _ = load_policy(str(POLICIES / "j_policy"))
    hands = possible_starting_hands(spec)
    n = len(hands)
    features = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    out = {}

    # Real play: exact reach of (h1, h2, c, r, a) with M02 opening and response, B's first P2 reply.
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    opening = np.load(M02 / "opening.npy")
    response = np.load(M02 / "response.npy", mmap_mode="r")
    p2_first = policy_rows(b, 1, features, np.arange(K, dtype=np.uint8)[:, None])
    reach, certain_call, raise_prob = np.zeros(5), np.zeros(5), np.zeros(5)
    for index, (c, r) in enumerate(combinations(range(K), 2)):
        w = deal * opening[:, c][:, None] * p2_first[c, :, r + 1][None, :]
        if w.sum() < 1e-9:
            continue
        actions = np.arange(r + 1, K)
        p1 = np.asarray(response[index], dtype=np.float64)[:, 1:][:, actions]
        histories = np.column_stack([np.full(len(actions), c), np.full(len(actions), r), actions]).astype(np.uint8)
        call = policy_rows(b, 1, features, histories)[:, :, 0]  # B's P2 call probability [a, h2]
        mass = np.einsum("ij,ia->aj", w, p1)                    # reach of (a, h2)
        for i, a in enumerate(actions):
            f = family(a)
            reach[f] += mass[i].sum()
            certain_call[f] += mass[i] @ (call[i] > .99)
            raise_prob[f] += mass[i] @ (1 - call[i])
    out["real_play"] = {"third_claim_reach": float(reach.sum()),
                        "share_with_b_call_above_0.99": float(certain_call.sum() / reach.sum()),
                        "by_family": {FAMILIES[f]: {"share": float(reach[f] / reach.sum()),
                                                    "b_call_above_0.99": float(certain_call[f] / max(reach[f], 1e-12)),
                                                    "b_raise_probability": float(raise_prob[f] / max(reach[f], 1e-12))}
                                      for f in range(5)}}

    # Benchmark: label = exact immediate-call term + sampled raise part.
    s = np.load(BENCH / "states.npz")
    first, second = (np.load(BENCH / f"labels_{i}.npy").astype(np.float64) for i in (0, 1))
    label = (first + second) / 2
    claims, source, group = s["claims"].astype(np.int64), s["source"], s["group_id"]
    history = np.zeros((len(claims), K), np.float32)
    history[np.arange(len(claims))[:, None], claims] = 1
    x = torch.from_numpy(np.concatenate([features[s["h1"]], history], 1))
    sign = np.where(s["latest_truth"].astype(bool), 1.0, -1.0)  # P1 payoff if P2 calls P1's latest claim
    fam = family(claims[:, 2])
    out["benchmark"] = {"states": int(len(claims)),
                        "family_share": {FAMILIES[f]: float(np.mean(fam == f)) for f in range(5)},
                        "family_count": {FAMILIES[f]: int(np.sum(fam == f)) for f in range(5)},
                        "mixed_stratum_family_share": {FAMILIES[f]: float(np.mean(fam[source == 0] == f)) for f in range(5)}}
    for option, policy in (("B", b), ("J", j)):
        with torch.inference_mode():
            logits = policy.model_p2(x)
            logits[:, 1:][torch.arange(K)[None, :] <= torch.from_numpy(claims[:, 2])[:, None]] = -torch.inf
            call = torch.softmax(logits, 1)[:, 0].numpy().astype(np.float64)
        column = 0 if option == "B" else 1
        raise_part = label[:, column] - call * sign
        noise = (first[:, column] - second[:, column]) / 2
        out["benchmark"][option] = {
            "share_call_above_0.99": float(np.mean(call > .99)),
            "label_variance": float(label[:, column].var()),
            "raise_part_variance": float(raise_part.var()),
            "variance_explained_by_exact_call_term": float(1 - raise_part.var() / label[:, column].var()),
            "by_family": {FAMILIES[f]: {"states": int(np.sum(fam == f)),
                                        "mean_call": float(call[fam == f].mean()),
                                        "label_sd": float(label[fam == f, column].std()),
                                        "raise_part_sd": float(raise_part[fam == f].std()),
                                        "label_noise_sd_128": float(noise[fam == f].std())}
                          for f in range(5) if np.any(fam == f)}}

    # Complete action groups: who varies within a root, and how close the sibling actions are.
    roots = [tuple(int(v) for v in r) for r in s["selected_roots"]]
    by_root = {}
    for g, root in enumerate(map(tuple, s["group_root"])):
        by_root.setdefault(root, []).append((int(s["group_h0"][g]), int(s["group_h1"][g])))
    groups = {"roots": [f"{claim_short(b.rules, c)}->{claim_short(b.rules, r)}" for c, r in roots],
              "root_reach": [float(v) for v in s["selected_root_reach"]],
              "distinct_p1_hands_per_root": sorted(len({a for a, _ in v}) for v in by_root.values()),
              "max_p2_hands_sharing_a_p1_hand": max(max(Counter(a for a, _ in v).values()) for v in by_root.values())}
    for column, option in enumerate(("B", "J")):
        gaps, flips = [], 0
        for g in range(len(s["group_root"])):
            idx = np.flatnonzero(group == g)
            if len(idx) < 2:  # a root at 67 leaves only the final claim
                continue
            v = np.sort(label[idx, column])[::-1]
            gaps.append(v[0] - v[1])
            flips += int(np.argmax(first[idx, column]) != np.argmax(second[idx, column]))
        diff_sd = np.std(first[source == 2, column] - second[source == 2, column]) / np.sqrt(2)  # sd of a 128-rollout difference
        groups[option] = {"groups_with_two_or_more_actions": len(gaps),
                          "median_best_second_gap": float(np.median(gaps)),
                          "share_gap_below_two_difference_sd": float(np.mean(np.asarray(gaps) < 2 * diff_sd)),
                          "best_action_differs_between_streams": flips}
    out["groups"] = groups
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
