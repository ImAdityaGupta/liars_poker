"""Freeze independent B/J continuation labels for 69-claim value-model audits."""
from __future__ import annotations

import argparse
from hashlib import sha256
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

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_nested_table_first import fallback_policy_rows
from scripts.train_cfr69_nested_leaf_values import rollout_labels, sample_leaves


def uniform_legal_leaves(pairs: np.ndarray, weights: np.ndarray,
                         triples: np.ndarray, count: int,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give each third-claim band equal coverage, then sample legal triples."""
    bands = ((0, 20), (20, 40), (40, 60), (60, 69))
    indices = []
    for band, (lo, hi) in enumerate(bands):
        choices = np.flatnonzero((triples[:, 2] >= lo) & (triples[:, 2] < hi))
        if not len(choices):
            raise ValueError(f"Empty third-claim band {band}")
        n = count // len(bands) + (band < count % len(bands))
        indices.append(rng.choice(choices, size=n, replace=len(choices) < n))
    sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
    return sampled[:, 0], sampled[:, 1], triples[np.concatenate(indices)]


def sibling_leaves(engine: BatchedOpeningRollout, opening: np.ndarray,
                   pairs: np.ndarray, weights: np.ndarray, root_count: int,
                   pairs_per_root: int, rng: np.random.Generator):
    """Retain every P1 raise for the same private deal at each selected root."""
    k = engine.n_claims
    public = np.asarray(list(combinations(range(k), 2)), dtype=np.uint8)
    first = fallback_policy_rows(engine, 1, np.arange(k, dtype=np.uint8)[:, None])
    first = first.cpu().numpy()
    masses = np.empty(len(public), dtype=np.float64)
    h0, h1 = pairs[:, 0], pairs[:, 1]
    for i, (c, r) in enumerate(public):
        masses[i] = np.dot(weights, opening[h0, c] * first[c, h1, r + 1])
    bands = ((0, 12), (12, 32), (32, 63), (63, k))
    selected = []
    for band, (lo, hi) in enumerate(bands):
        eligible = np.flatnonzero((public[:, 1] >= lo) & (public[:, 1] < hi)
                                      & (public[:, 1] < k - 1)
                                      & (masses > 0))
        n = root_count // len(bands) + (band < root_count % len(bands))
        selected.extend(sorted(eligible, key=lambda i: -masses[i])[:n])
    if len(selected) < root_count:
        selected.extend(i for i in np.argsort(-masses) if i not in selected)
    selected = selected[:root_count]
    leaves_h0, leaves_h1, leaves_claims, leaves_group = [], [], [], []
    group_root, group_h0, group_h1, group_reach, call_payoff = [], [], [], [], []
    for index in selected:
        c, r = (int(x) for x in public[index])
        pair_mass = weights * opening[h0, c] * first[c, h1, r + 1]
        positive = int(np.count_nonzero(pair_mass))
        if positive < pairs_per_root:
            raise ValueError(f"Root {(c, r)} has only {positive} supported pairs")
        chosen = rng.choice(len(pairs), size=pairs_per_root, replace=False,
                            p=pair_mass / pair_mass.sum())
        actions = np.arange(r + 1, k, dtype=np.uint8)
        for pair_index in chosen:
            a, b = (int(x) for x in pairs[pair_index])
            group = len(group_root)
            group_root.append((c, r))
            group_h0.append(a)
            group_h1.append(b)
            group_reach.append(float(pair_mass[pair_index]))
            true = bool(engine.truth[r, a, b])
            call_payoff.append(-1 if true else 1)
            leaves_h0.extend([a] * len(actions))
            leaves_h1.extend([b] * len(actions))
            leaves_claims.extend((c, r, int(x)) for x in actions)
            leaves_group.extend([group] * len(actions))
    return (np.asarray(leaves_h0, dtype=np.uint8),
            np.asarray(leaves_h1, dtype=np.uint8),
            np.asarray(leaves_claims, dtype=np.uint8).reshape(-1, 3),
            np.asarray(leaves_group, dtype=np.int32),
            np.asarray(group_root, dtype=np.uint8).reshape(-1, 2),
            np.asarray(group_h0, dtype=np.uint8),
            np.asarray(group_h1, dtype=np.uint8),
            np.asarray(group_reach, dtype=np.float64),
            np.asarray(call_payoff, dtype=np.int8),
            public[selected], masses[selected])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--opening", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mixed", type=int, default=4096)
    ap.add_argument("--uniform", type=int, default=2048)
    ap.add_argument("--roots", type=int, default=32)
    ap.add_argument("--pairs-per-root", type=int, default=16)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if (args.mixed < 1 or args.uniform < 4 or args.roots < 4 or
            args.pairs_per_root < 1 or args.reps < 2 or args.batch < 1):
        ap.error("Invalid benchmark size")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen benchmark: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    j = BatchedOpeningRollout(str(args.blueprint), "cuda", opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, b.hands)
    opening = np.load(args.opening)
    if opening.shape != (len(b.hands), b.n_claims):
        raise ValueError("Opening policy shape does not match the game")
    rng = np.random.default_rng(args.seed)
    mh0, mh1, mc, _ = sample_leaves(b, opening, pairs, weights, args.mixed, rng)
    triples = np.asarray(list(combinations(range(b.n_claims), 3)), dtype=np.uint8)
    uh0, uh1, uc = uniform_legal_leaves(pairs, weights, triples, args.uniform, rng)
    (sh0, sh1, sc, sg, group_root, group_h0, group_h1, group_reach,
     call_payoff, selected_roots, selected_reach) = sibling_leaves(
        b, opening, pairs, weights, args.roots, args.pairs_per_root, rng)
    h0 = np.concatenate((mh0, uh0, sh0)).astype(np.uint8)
    h1 = np.concatenate((mh1, uh1, sh1)).astype(np.uint8)
    claims = np.concatenate((mc, uc, sc)).astype(np.uint8)
    source = np.concatenate((np.zeros(len(mc), np.uint8),
                             np.ones(len(uc), np.uint8),
                             np.full(len(sc), 2, np.uint8)))
    group_id = np.concatenate((np.full(len(mc) + len(uc), -1, np.int32), sg))
    if not (np.all(claims[:, 0] < claims[:, 1]) and
            np.all(claims[:, 1] < claims[:, 2])):
        raise AssertionError("Non-increasing benchmark history")
    truth = b.truth[torch.as_tensor(claims[:, 2], device="cuda", dtype=torch.long),
                    torch.as_tensor(h0, device="cuda", dtype=torch.long),
                    torch.as_tensor(h1, device="cuda", dtype=torch.long)].cpu().numpy()
    state_seconds = time.perf_counter() - started
    np.savez_compressed(args.output / "states.npz", h0=h0, h1=h1, claims=claims,
                        source=source, group_id=group_id, latest_truth=truth,
                        group_root=group_root, group_h0=group_h0, group_h1=group_h1,
                        group_reach=group_reach, call_p1_payoff=call_payoff,
                        selected_roots=selected_roots, selected_root_reach=selected_reach)
    streams = []
    for stream in (0, 1):
        began = time.perf_counter()
        label_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 100 + stream]))
        labels = rollout_labels([b, j], h0, h1, claims, args.reps, args.batch,
                                label_rng)
        np.save(args.output / f"labels_{stream}.npy", labels)
        streams.append({"seed_component": 100 + stream,
                        "seconds": time.perf_counter() - began})
    a, z = (np.load(args.output / f"labels_{i}.npy") for i in (0, 1))
    manifest = {"spec": "69_claim", "immutable_benchmark": True,
                "policy_after_cut": "P1 B; P2 B or J", "options": ["B", "J"],
                "blueprint": str(args.blueprint), "j_policy": str(args.j_policy),
                "opening": str(args.opening), "seed": args.seed,
                "source_codes": {"0": "M02 opening, B conditional raises with forced legal exploration",
                                 "1": "uniform legal triples within four third-claim bands",
                                 "2": "all P1 raises for reached hand pairs at selected public roots"},
                "states": len(h0), "mixed": len(mc), "uniform": len(uc),
                "sibling_leaves": len(sc), "sibling_groups": len(group_root),
                "roots": len(selected_roots), "reps_per_stream": args.reps,
                "label_streams": streams, "state_seconds": state_seconds,
                "independent_stream_difference_rmse": np.sqrt(
                    np.mean((a.astype(np.float64) - z.astype(np.float64)) ** 2,
                            axis=0)).tolist(),
                "files_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(args.output.glob("*.np*"))}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                                 encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
