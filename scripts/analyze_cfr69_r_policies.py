"""How the R series' two P2 decisions differ from each other, from B and from J.

R saves P2's first reply to P1's opening and P2's second decision after P1's response; B plays everything else.
Exact over the ordered deal distribution. P1 plays B's opening and response unless stated; M08's opening and first
response (the nested meta tables), and each R's own optimized-early attacker
(evaluation_rNN/optimized_early_d1/early_policy.npz), are also used as P1. Each P2 policy
meets P1 through its own first reply. Pairwise distances use a common weighting: P1 = B, and P2's first reply the
mean of all compared policies' first replies. The P1 hand posterior at P2's second decision does not depend on P2's
policy (P2's actions depend only on its own hand), so it is computed once per P1 path. Nothing here trains or plays
games. Writes docs/figures/cfr69_r_policies.json.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.analyze_cfr69_claim_support import requirements
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import family_blocks, policy_rows

A = ROOT / "artifacts"
R = A / "cfr69_r_policy_compare_20261025"  # copied from the 5090's cfr69_r_meta_20261024
M08 = A / "cfr69_nested_meta_20261021/solve_m08/snapshot_04000"
ROUNDS = [f"R{i:02d}" for i in range(1, 100) if (R / f"solve_r{i:02d}/snapshot_02000/complete.json").exists()]
OUTPUT = ROOT / "docs/figures/cfr69_r_policies.json"
SKIP = 1e-10  # (opening, first reply) public pairs below this reach are skipped; the skipped mass is reported


def main() -> None:
    started = time.perf_counter()
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))
    hands = possible_starting_hands(spec)
    n, k = len(hands), len(b.rules.claims)
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    held_counts = counts.astype(int)
    req = requirements(b.rules, spec.ranks)
    truth = ((held_counts[None, :, None, :] + held_counts[None, None, :, :]) >= req[:, None, None, :]).all(-1)
    truth_t = torch.as_tensor(truth, dtype=torch.float64)
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    blocks = family_blocks(b.rules.claims)
    kinds = [kind for kind, _, _ in blocks]
    F = len(kinds)
    family_of = np.zeros(k, dtype=int)
    for f, (_, lo, hi) in enumerate(blocks):
        family_of[lo:hi] = f

    names = ["B", "J", *ROUNDS]
    no_history = np.empty((1, 0), dtype=np.uint8)
    first_claim = np.arange(k, dtype=np.uint8)[:, None]
    first = {"B": policy_rows(b, 1, counts, first_claim).astype(np.float64),
             "J": policy_rows(j, 1, counts, first_claim).astype(np.float64)}
    triples = np.asarray(list(combinations(range(k), 3)), dtype=np.int64)
    widths = k - triples[:, 2]
    offsets = np.r_[0, np.cumsum(widths * n)]
    triple_start = {}
    for i, (c, r, a) in enumerate(triples):
        triple_start.setdefault((int(c), int(r)), i)
    second = {}
    for name in ROUNDS:
        snap = R / f"solve_{name.lower()}/snapshot_02000"
        info = json.loads((snap / "complete.json").read_text())
        assert info["format"] == "p2-first-and-packed-second-v1" and info["iteration"] == 2000
        first[name] = np.load(snap / "p2_first.npy").astype(np.float64)
        second[name] = np.load(snap / "p2_second_packed.npy", mmap_mode="r")
        assert second[name].shape == (offsets[-1],)
    for name in names:
        assert first[name].shape == (k, n, k + 1) and np.allclose(first[name].sum(2), 1, atol=1e-3)

    pair_list = [(c, r) for c in range(k) for r in range(c + 1, k)]
    b_open = policy_rows(b, 0, counts, no_history)[0, :, 1:].astype(np.float64)  # [P1 hand, claim]
    b_resp_rows = policy_rows(b, 0, counts, np.asarray(pair_list, dtype=np.uint8)).astype(np.float64)
    b_resp = {pair: b_resp_rows[i] for i, pair in enumerate(pair_list)}  # [P1 hand, CALL + claims]

    def second_rows(name, c, r):
        """P2's second decision at (c, r, a) for every a > r: [a, P2 hand, CALL + claims]."""
        count = k - 1 - r
        if count <= 0:
            return np.zeros((0, n, k + 1))
        if name in ("B", "J"):
            hist = np.stack([np.full(count, c), np.full(count, r), np.arange(r + 1, k)], 1).astype(np.uint8)
            return policy_rows(b if name == "B" else j, 1, counts, hist).astype(np.float64)
        start = triple_start[(c, r)]
        rows = np.zeros((count, n, k + 1))
        for i in range(count):
            t = start + i
            a = int(triples[t, 2])
            packed = np.asarray(second[name][offsets[t]:offsets[t + 1]], dtype=np.float64).reshape(n, k - a)
            rows[i, :, 0] = packed[:, 0]
            rows[i, :, a + 2:] = packed[:, 1:]
        return rows

    attackers = {}
    for name in ROUNDS:
        path = R / f"evaluation_{name.lower()}/optimized_early_d1/early_policy.npz"
        if path.exists():
            z = np.load(path)
            opening, response = z["opening"].astype(int), z["response"].astype(int)
            attackers[f"D1({name})"] = (np.eye(k)[opening], response)

    # P1 paths: B, and each attacker. A path gives P1's opening [x, c] and its response rows [x, CALL + claims].
    def b_path_resp(c, r):
        return b_resp[(c, r)]

    def attacker_resp(response):
        def resp(c, r):
            out = np.zeros((n, k + 1))
            act = response[c, r]
            out[act < 0, 0] = 1.0
            raised = act >= 0
            out[np.flatnonzero(raised), act[raised] + 1] = 1.0
            return out
        return resp

    m08_open = np.load(M08 / "opening.npy").astype(np.float64)  # [P1 hand, claim]
    m08_resp_rows = np.load(M08 / "response.npy", mmap_mode="r")  # [pair, P1 hand, CALL + claims], pair_list order
    assert m08_open.shape == (n, k) and m08_resp_rows.shape == (len(pair_list), n, k + 1)
    pair_index = {pair: i for i, pair in enumerate(pair_list)}

    def m08_path_resp(c, r):
        return np.asarray(m08_resp_rows[pair_index[(c, r)]], dtype=np.float64)

    paths = {"B": (b_open, b_path_resp), "M08": (m08_open, m08_path_resp)}
    for label, (opening, response) in attackers.items():
        paths[label] = (opening, attacker_resp(response))

    def first_stats(opening):
        """P2's first reply when P1 opens with `opening`, per policy, by opening family."""
        acc = {name: np.zeros((F, 6 + F)) for name in names}  # reach, call, call wins, raise true, jump, tv, families
        for c in range(k):
            w = deal * opening[:, c][:, None]
            w2 = w.sum(0)
            if w2.sum() < 1e-14:
                continue
            post = w / np.clip(w2[None], 1e-300, None)
            legal = np.arange(c + 1, k)
            p_true = np.einsum("aij,ij->ja", truth[legal].astype(float), post)
            c_true = (truth[c] * post).sum(0)
            fo = family_of[c]
            for name in names:
                row = first[name][c]
                m = w2[:, None] * row[:, 1:][:, legal]
                a = acc[name][fo]
                a[0] += w2.sum()
                a[1] += w2 @ row[:, 0]
                a[2] += w2 @ (row[:, 0] * (1 - c_true))
                a[3] += (m * p_true).sum()
                a[4] += m.sum(0) @ (legal - c)
                a[5] += .5 * w2 @ np.abs(row - first["B"][c]).sum(1)
                np.add.at(a[6:], family_of[legal], m.sum(0))
        return {name: summarize(acc[name]) for name in names}

    def summarize(acc):
        def one(a):
            reach, call, wins, true, jump, tv = a[:6]
            raised = reach - call
            return {"reach": float(reach), "call_rate": float(call / reach) if reach > 0 else None,
                    "call_wins": float(wins / call) if call > 0 else None,
                    "raise_p_true": float(true / raised) if raised > 1e-15 else None,
                    "mean_raise_jump_claims": float(jump / raised) if raised > 1e-15 else None,
                    "distance_from_b": float(tv / reach) if reach > 0 else None,
                    "raise_family_of_raises": {kinds[g]: float(a[6 + g] / raised) for g in range(F)
                                               if raised > 1e-15 and a[6 + g] > 0}}
        total = acc.sum(0)
        out = one(total)
        out["by_family"] = {kinds[f]: one(acc[f]) for f in range(F) if acc[f, 0] > 0}
        return out

    out = {"policies": names, "first_reply": {}, "second_decision": {}, "pairwise_distance": {},
           "p2_reaches_second_decision": {}, "skipped_pair_mass": {}}
    out["first_reply"]["B"] = first_stats(b_open)
    out["first_reply"]["M08"] = first_stats(m08_open)
    for label, (opening, _) in attackers.items():
        out["first_reply"][label] = first_stats(opening)
    print(f"first replies done {time.perf_counter() - started:.0f}s", flush=True)

    mix_first = np.mean([first[name] for name in names], axis=0)
    first_tv = np.zeros((len(names), len(names)))
    for c in range(k):
        w2 = (deal * b_open[:, c][:, None]).sum(0)
        for p in range(len(names)):
            for q in range(p + 1, len(names)):
                first_tv[p, q] += .5 * w2 @ np.abs(first[names[p]][c] - first[names[q]][c]).sum(1)
    first_tv += first_tv.T
    out["pairwise_distance"]["first_reply_p1_b"] = first_tv.tolist()

    # Second decision: for each P1 path, walk every (opening, first reply) public pair with non-negligible reach.
    second_tv = np.zeros((len(names), len(names)))
    second_tv_mass = 0.
    for label, (opening, resp) in paths.items():
        acc = {name: np.zeros((F, 6 + F)) for name in names}
        skipped = 0.
        is_b = label == "B"
        for c, r in pair_list:
            base = deal * opening[:, c][:, None]  # [x, y]
            if base.sum() < 1e-14:
                continue
            # P2's first-reply weight: its own for per-policy stats, the mean for the pairwise distance.
            weight = {name: first[name][c, :, r + 1] for name in names}
            reach = max(float((base * weight[name][None]).sum()) for name in names)
            if reach < SKIP:  # the mean first reply's reach is never larger
                skipped += reach
                continue
            p1 = resp(c, r)  # [x, CALL + claims]
            legal_a = np.arange(r + 1, k)
            if len(legal_a) == 0:
                continue
            w = base[None] * p1[:, legal_a + 1].T[:, :, None]  # [a, x, y], before P2's first-reply weight
            w2 = w.sum(1)  # [a, y]
            if w2.sum() < 1e-16:
                continue
            post = torch.as_tensor(w / np.clip(w2[:, None], 1e-300, None))  # [a, x, y]
            # P(claim true | P2 hand y, history) for every claim: [a, y, claim]
            p_true = torch.einsum("axy,bxy->ayb", post, truth_t).numpy()
            a_true = p_true[np.arange(len(legal_a)), :, legal_a]  # [a, y]
            jump = np.arange(k)[None, :] - legal_a[:, None]  # [a, claim]
            rows = {name: second_rows(name, c, r) for name in names}
            for name in names:
                ww = w2 * weight[name][None]  # [a, y]
                if ww.sum() <= 0:
                    continue
                s = rows[name]
                raises = s[:, :, 1:]  # [a, y, claim]
                m = ww[:, :, None] * raises
                for i, a in enumerate(legal_a):
                    f = family_of[a]
                    row = acc[name][f]
                    row[0] += ww[i].sum()
                    row[1] += ww[i] @ s[i, :, 0]
                    row[2] += ww[i] @ (s[i, :, 0] * (1 - a_true[i]))
                    row[3] += (m[i] * p_true[i]).sum()
                    row[4] += m[i].sum(0) @ jump[i]
                    row[5] += .5 * ww[i] @ np.abs(s[i] - rows["B"][i]).sum(1)
                    np.add.at(row[6:], family_of, m[i].sum(0))
            if is_b:
                wm = w2 * mix_first[c, :, r + 1][None]
                second_tv_mass += wm.sum()
                for p in range(len(names)):
                    for q in range(p + 1, len(names)):
                        second_tv[p, q] += .5 * (wm[:, :, None] * np.abs(rows[names[p]] - rows[names[q]])).sum()
        out["second_decision"][label] = {name: summarize(acc[name]) for name in names}
        out["p2_reaches_second_decision"][label] = {
            name: float(acc[name][:, 0].sum()) for name in names}
        out["skipped_pair_mass"][label] = skipped
        print(f"{label} second decisions done {time.perf_counter() - started:.0f}s", flush=True)
    second_tv += second_tv.T
    out["pairwise_distance"]["second_decision_p1_b_mean_first"] = (second_tv / second_tv_mass).tolist()
    out["seconds"] = time.perf_counter() - started
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUTPUT} in {out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
