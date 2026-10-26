"""Matched whole-game Q/R cross-play and standardized P2 action comparison."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.cfr69_r_policy import RPolicy, make_responder
from scripts.evaluate_cfr69_r import play, summarize
from scripts.cfr69_four_storage import save_json


def sample_rows(probs: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Use one shared uniform per decision for all compared strategies."""
    cdf = np.cumsum(probs, axis=1)
    if bool(np.any(cdf[:, -1] <= 0)):
        raise AssertionError('Encountered a policy row with zero mass')
    threshold = uniforms[:, None] * cdf[:, -1:]
    return np.minimum((cdf < threshold).sum(axis=1), probs.shape[1] - 1)


def paired_summary(target: np.ndarray, baseline: np.ndarray) -> dict:
    diff = np.asarray(target, np.float64) - np.asarray(baseline, np.float64)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    return dict(p2_win_delta=mean, ci95=[mean-1.96*se, mean+1.96*se])


def p2_summary(values: np.ndarray) -> dict:
    returns = 1.0 - 2.0*np.asarray(values, np.float32)
    return summarize(returns)


def load_policy(blueprint: Path, b_snapshot: Path, name: str,
                q_snapshot: Path, r_root: Path) -> RPolicy:
    r06 = r_root/'solve_r06/snapshot_02000'
    if name in ('Q08_FIRST_R06_SECOND', 'B_FIRST_R06_SECOND'):
        snapshot = r06
    elif name == 'R06_FIRST_B_SECOND' or name in ('B', 'Q08'):
        snapshot = b_snapshot
    else:
        snapshot = r_root/f'solve_{name.lower()}/snapshot_02000'
    policy = RPolicy(blueprint, snapshot, group_kernel='native')
    first_path = (q_snapshot/'p2_first.npy' if name in ('Q08', 'Q08_FIRST_R06_SECOND')
                  else r06/'p2_first.npy' if name == 'R06_FIRST_B_SECOND'
                  else b_snapshot/'p2_first.npy' if name == 'B_FIRST_R06_SECOND'
                  else None)
    if first_path is not None:
        first = np.load(first_path, mmap_mode='r')
        if first.shape != policy.first.shape:
            raise ValueError('Q first reply has unexpected shape')
        policy.first = first
        policy.first_gpu = torch.as_tensor(np.array(first), device='cuda')
        policy.cache.clear()
    return policy


def load_early(path: Path) -> dict:
    with np.load(path) as saved:
        return {key: torch.as_tensor(saved[key].astype(np.int64), device='cuda')
                for key in ('opening', 'response')}


def fixed_m(path: Path, k: int) -> dict:
    index = torch.full((k, k), -1, device='cuda', dtype=torch.long)
    public = np.asarray(list(combinations(range(k), 2)))
    index[tuple(torch.as_tensor(public.T, device='cuda'))] = torch.arange(len(public), device='cuda')
    return {key: torch.as_tensor(np.load(path/f'{key}.npy'), device='cuda')
            for key in ('opening', 'response')} | {'index': index}


def score_profiles(args, names, pairs, draws, policies, m10):
    """Compare action tables on the same M10 opening and B-reply histories."""
    h0, h1 = pairs.T
    with torch.inference_mode():
        m_open = np.load(args.m10/'opening.npy')
        m_response = np.load(args.m10/'response.npy', mmap_mode='r')
        index = np.full((69, 69), -1, np.int32)
        for i, (c, r) in enumerate(combinations(range(69), 2)):
            index[c, r] = i
        c = sample_rows(m_open[h0], draws[:, 0])
        first = {name: np.asarray(policies[name].first[c, h1], np.float32)
                 for name in names}
        b_reply = sample_rows(first['B'], draws[:, 1])
        active = np.flatnonzero(b_reply > 0)
        r = b_reply[active] - 1
        p1_reply = sample_rows(m_response[index[c[active], r], h0[active]], draws[active, 2])
        active = active[p1_reply > 0]
        r = r[p1_reply > 0]
        a = p1_reply[p1_reply > 0] - 1
        if bool(np.any(a <= r)):
            raise AssertionError('Illegal sampled M10 response')
        history = torch.zeros((len(active), 69), device='cuda')
        ar = torch.arange(len(active), device='cuda')
        for claim in (c[active], r, a):
            history[ar, torch.as_tensor(claim, device='cuda')] = 1
        last = torch.as_tensor(a, device='cuda')
        hand = torch.as_tensor(h1[active], device='cuda')
        second = {name: policies[name].probs(history, last, hand, 3).cpu().numpy()
                  for name in names}
        output = {}
        for name in names:
            p = first[name]
            act = sample_rows(p, draws[:, 1])
            yes = np.flatnonzero(act > 0)
            rr = act[yes] - 1
            response = sample_rows(m_response[index[c[yes], rr], h0[yes]], draws[yes, 2])
            tv_first_b = float(np.mean(np.abs(p-first['B']).sum(axis=1)/2))
            tv_first_q = float(np.mean(np.abs(p-first['Q08']).sum(axis=1)/2))
            tv_second_b = float(np.mean(np.abs(second[name]-second['B']).sum(axis=1)/2))
            output[name] = dict(
                first_tv_vs_B=tv_first_b, first_tv_vs_Q08=tv_first_q,
                first_call_probability=float(p[:, 0].mean()),
                second_tv_vs_B=tv_second_b,
                second_call_probability_on_B_reached_roots=float(second[name][:, 0].mean()),
                second_reach_vs_M10=float((response > 0).sum()/len(pairs)),
                first_contexts=len(pairs), second_contexts=len(active),
                context='M10 opening for first reply; M10+B prefix for second reply')
        return output


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', type=Path, required=True)
    ap.add_argument('--j-policy', type=Path, required=True)
    ap.add_argument('--b-snapshot', type=Path, required=True)
    ap.add_argument('--q-snapshot', type=Path, required=True)
    ap.add_argument('--q-early', type=Path, required=True)
    ap.add_argument('--r-root', type=Path, required=True)
    ap.add_argument('--m10', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--games', type=int, default=65536)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=202610251)
    ap.add_argument('--ablations', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    names = ['B', 'Q08', 'R01', 'R05', 'R06', 'R07']
    if args.ablations:
        names += ['R06_FIRST_B_SECOND', 'B_FIRST_R06_SECOND',
                  'Q08_FIRST_R06_SECOND']
    attackers = ['B', 'J', 'M10', 'optimized_Q08_D1',
                 'optimized_R01_D1', 'optimized_R06_D1']
    source = {name: load_policy(args.blueprint, args.b_snapshot, name,
                                args.q_snapshot, args.r_root)
              for name in ('Q08', 'R01', 'R06')}
    responder = {name: make_responder(source[name]) for name in source}
    early = {'Q08': load_early(args.q_early),
             'R01': load_early(args.r_root/'evaluation_r01/optimized_early_d1/early_policy.npz'),
             'R06': load_early(args.r_root/'evaluation_r06/optimized_early_d1/early_policy.npz')}
    p0 = source['Q08']
    deal_pairs, weights = deal_distribution(p0.spec, p0.engine.hands)
    rng = np.random.default_rng(args.seed)
    pair = deal_pairs[rng.choice(len(deal_pairs), args.games, p=weights)]
    draws = rng.random((args.games, 70), dtype=np.float32)
    m10 = fixed_m(args.m10, p0.k)
    j_engine = BatchedOpeningRollout(str(args.j_policy), 'cuda', opponent=str(args.blueprint))
    results = {}
    profiles = {}
    for name in names:
        target = load_policy(args.blueprint, args.b_snapshot, name,
                             args.q_snapshot, args.r_root)
        for attacker in attackers:
            output = args.output/f'{name}_{attacker}.npy'
            if output.exists():
                values = np.load(output)
                if values.shape != (args.games,):
                    raise ValueError(f'Wrong saved evaluation length: {output}')
            else:
                values = np.empty(args.games, np.float32)
                for at in range(0, args.games, args.batch):
                    stop = min(args.games, at+args.batch)
                    kwargs = {}
                    if attacker == 'J': kwargs['j'] = j_engine
                    elif attacker == 'M10': kwargs['m'] = m10
                    elif attacker.startswith('optimized_'):
                        key = attacker.split('_')[1]
                        kwargs = dict(br=responder[key], early=early[key],
                                      attacker_engine=source[key].engine)
                    returns = play(target, attacker, pair[at:stop, 0],
                                   pair[at:stop, 1], draws[at:stop], **kwargs)
                    values[at:stop] = (1.0-returns)/2.0
                temporary = output.with_suffix('.tmp.npy')
                np.save(temporary, values)
                temporary.replace(output)
            results.setdefault(attacker, {})[name] = p2_summary(values)
            save_json(args.output/'progress.json', dict(status='running',
                       completed=sum((args.output/f'{n}_{a}.npy').exists()
                                     for n in names for a in attackers),
                       total=len(names)*len(attackers), latest=f'{name}/{attacker}'))
            print(name, attacker, results[attacker][name]['p2_win'], flush=True)
        profiles[name] = target
    paired = {}
    requested_pairs = [('Q08', 'B'), ('R01', 'B'), ('R05', 'Q08'),
                       ('R06', 'Q08'), ('R07', 'Q08'),
                       ('R06_FIRST_B_SECOND', 'B'),
                       ('B_FIRST_R06_SECOND', 'B'),
                       ('Q08_FIRST_R06_SECOND', 'Q08'),
                       ('R06', 'R06_FIRST_B_SECOND')]
    pairwise = {}
    for attacker in attackers:
        base = np.load(args.output/f'B_{attacker}.npy')
        paired[attacker] = {name: paired_summary(
            np.load(args.output/f'{name}_{attacker}.npy'), base)
            for name in names if name != 'B'}
        pairwise[attacker] = {
            f'{a}_minus_{b}': paired_summary(
                np.load(args.output/f'{a}_{attacker}.npy'),
                np.load(args.output/f'{b}_{attacker}.npy'))
            for a, b in requested_pairs if a in names and b in names}
    action = score_profiles(args, names, pair, draws, profiles, m10)
    save_json(args.output/'metrics.json', dict(games=args.games, seed=args.seed,
              defenders=names, attackers=attackers, scores=results,
              paired_vs_B=paired, pairwise=pairwise, action_profiles=action))
    save_json(args.output/'progress.json', dict(status='complete',
              completed=len(names)*len(attackers), total=len(names)*len(attackers)))


if __name__ == '__main__':
    main()
