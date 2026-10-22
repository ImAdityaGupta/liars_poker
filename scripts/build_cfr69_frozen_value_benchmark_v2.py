"""Freeze reach-aware B/J three-claim continuation labels and solver decision groups.

The play distribution is a named P1 opening/response snapshot against B's first
P2 reply. P1 groups contain every compatible P2 hand and legal P1 raise for a
fixed public root and P1 hand. P2 groups contain every compatible P1 hand for a
fixed three-claim history and P2 hand. Rollout draws are keyed by private deal,
replicate, and stream so sibling actions share random numbers.
"""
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
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def sample_rows(rows: np.ndarray, hands: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    draw = rng.random(len(hands))
    return (np.cumsum(rows[hands], axis=1) <= draw[:, None]).sum(axis=1).clip(
        0, rows.shape[1] - 1)


def on_policy(engine: BatchedOpeningRollout, pairs: np.ndarray, weights: np.ndarray,
              opening: np.ndarray, response: np.ndarray, first: np.ndarray,
              count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h0s, h1s, histories = [], [], []
    total = 0
    k = engine.n_claims
    pair_row = np.full((k, k), -1, np.int32)
    for i, (c, r) in enumerate(combinations(range(k), 2)):
        pair_row[c, r] = i
    while total < count:
        batch = max(8192, int((count - total) / .45) + 512)
        deals = pairs[rng.choice(len(pairs), size=batch, p=weights)]
        h0, h1 = deals[:, 0], deals[:, 1]
        c = sample_rows(opening, h0, rng)
        p2 = first[c, h1]
        r_action = (np.cumsum(p2, axis=1) <= rng.random(batch)[:, None]).sum(axis=1)
        keep = (r_action > 0) & (r_action <= k)
        h0, h1, c, r = h0[keep], h1[keep], c[keep], r_action[keep] - 1
        valid = (r > c) & (r < k)
        h0, h1, c, r = h0[valid], h1[valid], c[valid], r[valid]
        if not len(h0):
            continue
        p1 = response[pair_row[c, r], h0]
        a_action = (np.cumsum(p1, axis=1) <= rng.random(len(h0))[:, None]).sum(axis=1)
        keep = (a_action > 0) & (a_action <= k)
        h0, h1, c, r, a = h0[keep], h1[keep], c[keep], r[keep], a_action[keep] - 1
        valid = (a > r) & (a < k)
        h0, h1, c, r, a = h0[valid], h1[valid], c[valid], r[valid], a[valid]
        take = min(len(h0), count - total)
        h0s.append(h0[:take]); h1s.append(h1[:take])
        histories.append(np.column_stack((c[:take], r[:take], a[:take])))
        total += take
    return np.concatenate(h0s).astype(np.uint8), np.concatenate(h1s).astype(np.uint8), np.concatenate(histories).astype(np.uint8)


def selected_roots(k: int, deal: np.ndarray, opening: np.ndarray,
                   first: np.ndarray, roots: int, early: int) -> tuple[np.ndarray, np.ndarray]:
    public = np.asarray(list(combinations(range(k), 2)), dtype=np.uint8)
    mass = np.asarray([
        np.einsum('ij,i,j->', deal, opening[:, c], first[c, :, r + 1])
        for c, r in public], dtype=np.float64)
    eligible = np.flatnonzero((public[:, 1] < k - 1) & (mass > 0))
    early_eligible = eligible[public[eligible, 1] < 12]
    chosen = list(early_eligible[np.argsort(-mass[early_eligible])[:early]])
    for i in eligible[np.argsort(-mass[eligible])]:
        if i not in chosen:
            chosen.append(int(i))
        if len(chosen) == roots:
            break
    if len(chosen) != roots:
        raise ValueError('Insufficient positive-reach roots')
    return public[chosen], mass[chosen]


def build_groups(k: int, deal: np.ndarray, opening: np.ndarray,
                 response: np.ndarray, first: np.ndarray,
                 roots: np.ndarray, p1_hands: int, p2_hands: int,
                 triples_per_root: int):
    n = len(deal)
    triples, hs0, hs1, sources, groups, conditional = [], [], [], [], [], []
    p1_meta, p2_meta = [], []
    root_index = {(int(c), int(r)): i for i, (c, r) in enumerate(combinations(range(k), 2))}
    for c0, r0 in roots:
        c, r = int(c0), int(r0)
        pair_mass = deal * opening[:, c, None] * first[c, None, :, r + 1]
        marginal0 = pair_mass.sum(axis=1)
        best0 = np.argsort(-marginal0)[:p1_hands]
        for h0 in best0:
            if marginal0[h0] <= 0:
                continue
            gid = len(p1_meta)
            p1_meta.append((c, r, int(h0), float(marginal0[h0])))
            for h1 in np.flatnonzero(pair_mass[h0] > 0):
                weight = float(pair_mass[h0, h1] / marginal0[h0])
                for a in range(r + 1, k):
                    triples.append((c, r, a)); hs0.append(h0); hs1.append(h1)
                    sources.append(1); groups.append(gid); conditional.append(weight)
        # Pick reached triple nodes, not arbitrary late actions.
        action_reach = np.einsum('ij,ia->a', pair_mass,
                                 response[root_index[c, r], :, r + 2:])
        actions = np.arange(r + 1, k)
        for a in actions[np.argsort(-action_reach)[:triples_per_root]]:
            joint = pair_mass * response[root_index[c, r], :, a + 1, None]
            marginal1 = joint.sum(axis=0)
            for h1 in np.argsort(-marginal1)[:p2_hands]:
                if marginal1[h1] <= 0:
                    continue
                gid = len(p2_meta)
                p2_meta.append((c, r, int(a), int(h1), float(marginal1[h1])))
                for h0 in np.flatnonzero(joint[:, h1] > 0):
                    triples.append((c, r, int(a))); hs0.append(h0); hs1.append(h1)
                    sources.append(2); groups.append(gid)
                    conditional.append(float(joint[h0, h1] / marginal1[h1]))
    return (np.asarray(hs0, np.uint8), np.asarray(hs1, np.uint8),
            np.asarray(triples, np.uint8).reshape(-1, 3),
            np.asarray(sources, np.uint8), np.asarray(groups, np.int32),
            np.asarray(conditional, np.float32),
            np.asarray(p1_meta, np.float64), np.asarray(p2_meta, np.float64))


def uniform_legal(pairs: np.ndarray, weights: np.ndarray, k: int, count: int,
                  rng: np.random.Generator):
    triples = np.asarray(list(combinations(range(k), 3)), dtype=np.uint8)
    bands = ((0, 12), (12, 27), (27, 33), (33, 63), (63, k))
    chosen = []
    for lo, hi in bands:
        available = np.flatnonzero((triples[:, 2] >= lo) & (triples[:, 2] < hi))
        count_band = count // len(bands) + (lo == 0) * (count % len(bands))
        chosen.append(rng.choice(available, size=count_band, replace=len(available) < count_band))
    sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
    return sampled[:, 0].astype(np.uint8), sampled[:, 1].astype(np.uint8), triples[np.concatenate(chosen)]


def shared_uniforms(h0: np.ndarray, h1: np.ndarray, reps: int, k: int,
                    seed: int, stream: int) -> np.ndarray:
    """Counter-based draws shared by every action of the same private deal."""
    code = h0.astype(np.int64) * 256 + h1.astype(np.int64)
    unique, inverse = np.unique(code, return_inverse=True)
    with np.errstate(over='ignore'):
        key = (np.uint64(seed) + np.uint64(stream + 1) * np.uint64(0x9E3779B97F4A7C15)
               + unique.astype(np.uint64)[:, None, None] * np.uint64(0xD2B74407B1CE6E93)
               + np.arange(reps, dtype=np.uint64)[None, :, None] * np.uint64(0xCA5A826395121157)
               + np.arange(k, dtype=np.uint64)[None, None, :] * np.uint64(0x9E3779B185EBCA87))
        key = (key ^ (key >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        key = (key ^ (key >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        key ^= key >> np.uint64(31)
    floats = ((key >> np.uint64(40)).astype(np.float32) + .5) / np.float32(1 << 24)
    return floats[inverse].reshape(len(h0) * reps, k)


def label_stream(engines: list[BatchedOpeningRollout], h0: np.ndarray,
                 h1: np.ndarray, claims: np.ndarray, reps: int,
                 batch: int, seed: int, stream: int) -> np.ndarray:
    labels = np.empty((len(h0), 2), np.float32)
    for at in range(0, len(h0), batch):
        stop = min(at + batch, len(h0))
        hh0 = np.repeat(h0[at:stop], reps)
        hh1 = np.repeat(h1[at:stop], reps)
        cc = np.repeat(claims[at:stop], reps, axis=0)
        uniforms = shared_uniforms(h0[at:stop], h1[at:stop], reps,
                                   engines[0].n_claims, seed, stream)
        for option, engine in enumerate(engines):
            values = rollout_three_claim_prefix(engine, hh0, hh1, cc, uniforms)
            labels[at:stop, option] = values.reshape(-1, reps).mean(axis=1)
        if at % (batch * 100) == 0:
            print(json.dumps({'stream': stream, 'completed': stop, 'total': len(h0)}), flush=True)
    return labels


def call_probabilities(engines: list[BatchedOpeningRollout], h1: np.ndarray,
                       claims: np.ndarray, batch: int = 8192) -> np.ndarray:
    k = engines[0].n_claims
    result = np.empty((len(h1), 2), np.float32)
    for at in range(0, len(h1), batch):
        stop = min(at + batch, len(h1))
        history = torch.zeros((stop-at, k), dtype=torch.float32, device=engines[0].device)
        rows = torch.arange(stop-at, device=engines[0].device)[:, None]
        history[rows, torch.as_tensor(claims[at:stop].astype(np.int64), device=engines[0].device)] = 1
        hands = torch.as_tensor(h1[at:stop].astype(np.int64), device=engines[0].device)
        last = torch.as_tensor(claims[at:stop, 2].astype(np.int64), device=engines[0].device)
        for option, engine in enumerate(engines):
            with torch.inference_mode():
                x = torch.cat((engine.hand_features[hands], history), dim=1)
                logits = engine.model[1](x)
                logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= last[:, None], -torch.inf)
                result[at:stop, option] = torch.softmax(logits, 1)[:, 0].cpu().numpy()
    return result


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', type=Path, required=True)
    ap.add_argument('--j-policy', type=Path, required=True)
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--on-policy', type=int, default=20000)
    ap.add_argument('--roots', type=int, default=24)
    ap.add_argument('--early-roots', type=int, default=8)
    ap.add_argument('--p1-hands', type=int, default=4)
    ap.add_argument('--p2-hands', type=int, default=4)
    ap.add_argument('--triples-per-root', type=int, default=3)
    ap.add_argument('--coverage', type=int, default=4000)
    ap.add_argument('--reps', type=int, default=128)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--seed', type=int, default=20261024)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    b = BatchedOpeningRollout(str(args.blueprint), 'cuda')
    j = BatchedOpeningRollout(str(args.blueprint), 'cuda', opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, weights = deal_distribution(spec, b.hands)
    k, n = b.n_claims, len(b.hands)
    opening = np.load(args.snapshot / 'opening.npy').astype(np.float32)
    response = np.load(args.snapshot / 'response.npy', mmap_mode='r')
    if opening.shape != (n, k) or response.shape != (k*(k-1)//2, n, k+1):
        raise ValueError('Snapshot shape differs from game')
    first = fallback_policy_rows(b, 1, np.arange(k, dtype=np.uint8)[:, None]).cpu().numpy()
    deal = np.zeros((n, n), np.float64)
    deal[pairs[:, 0], pairs[:, 1]] = weights
    rng = np.random.default_rng(args.seed)
    oh0, oh1, oc = on_policy(b, pairs, weights, opening, response, first, args.on_policy, rng)
    roots, root_reach = selected_roots(k, deal, opening, first, args.roots, args.early_roots)
    gh0, gh1, gc, gs, gid, cw, p1_meta, p2_meta = build_groups(
        k, deal, opening, response, first, roots, args.p1_hands,
        args.p2_hands, args.triples_per_root)
    uh0, uh1, uc = uniform_legal(pairs, weights, k, args.coverage, rng)
    h0 = np.concatenate((oh0, gh0, uh0))
    h1 = np.concatenate((oh1, gh1, uh1))
    claims = np.concatenate((oc, gc, uc))
    source = np.concatenate((np.zeros(len(oh0), np.uint8), gs,
                             np.full(len(uh0), 3, np.uint8)))
    group_id = np.concatenate((np.full(len(oh0), -1, np.int32), gid,
                               np.full(len(uh0), -1, np.int32)))
    conditional = np.concatenate((np.ones(len(oh0), np.float32), cw,
                                  np.zeros(len(uh0), np.float32)))
    truth = b.truth[torch.as_tensor(claims[:, 2].astype(np.int64), device='cuda'),
                    torch.as_tensor(h0.astype(np.int64), device='cuda'),
                    torch.as_tensor(h1.astype(np.int64), device='cuda')].cpu().numpy()
    call = call_probabilities([b, j], h1, claims)
    call_term = call * np.where(truth[:, None], 1.0, -1.0)
    np.savez_compressed(args.output / 'states.npz', h0=h0, h1=h1, claims=claims,
                        source=source, group_id=group_id,
                        conditional_weight=conditional, latest_truth=truth,
                        call_probability=call, exact_call_term=call_term,
                        selected_roots=roots, selected_root_reach=root_reach,
                        p1_group_meta=p1_meta, p2_group_meta=p2_meta)
    print(json.dumps({'states': len(h0), 'on_policy': len(oh0),
                      'p1_groups': len(p1_meta), 'p2_groups': len(p2_meta),
                      'generation_s': time.perf_counter()-started}), flush=True)
    streams = []
    for stream in (0, 1):
        began = time.perf_counter()
        labels = label_stream([b, j], h0, h1, claims, args.reps, args.batch,
                              args.seed, stream)
        np.save(args.output / f'labels_{stream}.npy', labels)
        streams.append({'stream': stream, 'seconds': time.perf_counter()-began})
    a = np.load(args.output / 'labels_0.npy')
    z = np.load(args.output / 'labels_1.npy')
    manifest = {'spec': '69_claim', 'immutable_benchmark': True, 'version': 2,
                'continuation': 'P1 B, P2 B or J after third claim',
                'play_policy': 'named P1 snapshot through first response; P2 B first reply',
                'blueprint': str(args.blueprint), 'j_policy': str(args.j_policy),
                'snapshot': str(args.snapshot), 'seed': args.seed,
                'counts': {'total': len(h0), 'on_policy': len(oh0),
                           'p1_group_leaves': int((gs == 1).sum()),
                           'p2_group_leaves': int((gs == 2).sum()),
                           'coverage': len(uh0), 'p1_groups': len(p1_meta),
                           'p2_groups': len(p2_meta)},
                'roots': roots.tolist(), 'root_reach': root_reach.tolist(),
                'reps_per_stream': args.reps, 'shared_draw_key':
                'seed, stream, h0, h1, replicate, depth',
                'stream_seconds': streams, 'seconds': time.perf_counter()-started,
                'independent_stream_rmse': np.sqrt(np.mean((a-z)**2, axis=0)).tolist(),
                'file_sha256': {p.name: file_hash(p) for p in sorted(args.output.glob('*.np*'))},
                'policy_sha256': {str(p): file_hash(p) for p in (
                    args.blueprint/'metadata.json', args.blueprint/'blobs.npz',
                    args.j_policy/'metadata.json', args.j_policy/'blobs.npz',
                    args.snapshot/'opening.npy', args.snapshot/'response.npy')}}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'complete': True, 'counts': manifest['counts'],
                      'seconds': manifest['seconds']}), flush=True)


if __name__ == '__main__':
    main()
