"""Paired suffix comparison with fresh D1, with/without frozen attacker prefix.

CALL branches are integrated analytically; each sample is a weighted payoff,
not a Bernoulli outcome. CIs use sample variance of paired differences.
"""
import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_neural_suffix_policy import SuffixPolicy, responder
from scripts.evaluate_cfr69_neural_suffix import play
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from liars_poker.training.average_policy_refit import atomic_json


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    half = float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(mean=mean, ci95=[mean-half, mean+half], samples=len(x))


def main(a):
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    arrays, results = {}, dict(config=vars(a), cases={}, differences={})
    samples = draws = None
    common_reach = None
    for label, suffix in [('B', a.b), ('trained', a.suffix)]:
        policy = SuffixPolicy(suffix, a.m, a.r)
        if samples is None:
            pairs, weights = deal_distribution(policy.spec, policy.engine.hands)
            rng = np.random.default_rng(a.seed)
            samples = pairs[rng.choice(len(pairs), a.games, p=weights)]
            draws = rng.random((a.games, 70), dtype=np.float32)
            np.savez_compressed(out/'inputs.npz', pairs=samples, draws=draws)
            results['inputs_sha256'] = hashlib.sha256((out/'inputs.npz').read_bytes()).hexdigest()
        for mode in a.modes:
            for seat in (0, 1):
                key = f'{mode}_P{seat+1}_{label}'
                t = time.time()
                br = responder(policy)
                values, early, reach, depths = [], [], [], set()
                for at in range(0, a.games, a.batch):
                    end = min(at+a.batch, a.games)
                    audit = {}
                    x = play(policy, seat, samples[at:end], draws[at:end], br=br,
                             attacker_prefix=mode=='fixed', audit=audit)
                    assert np.isfinite(x).all() and x.min() >= -1e-6 and x.max() <= 1+1e-6
                    values.append(x); early.append(audit['early']); reach.append(audit['reach'])
                    depths.update(audit['d1_depths'])
                    atomic_json(out/'progress.json', dict(status='evaluating', case=key,
                                games=end, total=a.games, seconds=time.time()-t))
                x, pre, reached = map(np.concatenate, (values, early, reach))
                arrays[key] = x
                arrays[key+'_early'] = pre
                arrays[key+'_reach'] = reached
                if mode == 'fixed':
                    assert not depths or min(depths) == (5 if seat==0 else 4), depths
                    if common_reach is None: common_reach = reached
                    else: np.testing.assert_allclose(reached, common_reach, rtol=0, atol=1e-7)
                    if label == 'trained':
                        np.testing.assert_allclose(pre, arrays[f'{mode}_P{seat+1}_B_early'], rtol=0, atol=1e-7)
                    if seat == 1:
                        np.testing.assert_allclose(pre+arrays[f'{mode}_P1_{label}_early']+reached,
                                                   1, rtol=0, atol=5e-6)
                result = dict(**stats(x), seconds=time.time()-t,
                              four_claim_reach=float(reached.mean()), d1_depths=sorted(depths))
                results['cases'][key] = result
                if label == 'trained':
                    delta = x.astype(np.float64)-arrays[f'{mode}_P{seat+1}_B']
                    results['differences'][f'{mode}_P{seat+1}'] = stats(delta)
                np.savez_compressed(out/'samples.npz', **arrays)
                atomic_json(out/'metrics.json', results)
                print(json.dumps(dict(case=key, **result,
                           differences=results['differences'])), flush=True)
                br._probs.rows.clear(); br._reach.cache_clear()
                policy.engine.later_choices.clear(); policy.engine.responder=None
                del br
        del policy
        gc.collect(); torch.cuda.empty_cache()
    if set(a.modes) == {'fixed', 'free'}:
        for seat in (1, 2):
            interaction = (arrays[f'fixed_P{seat}_trained'].astype(np.float64)-arrays[f'fixed_P{seat}_B']
                          -arrays[f'free_P{seat}_trained']+arrays[f'free_P{seat}_B'])
            results['differences'][f'fixed_minus_free_P{seat}'] = stats(interaction)
    results['seconds'] = time.time()-started
    results['audit'] = 'Prefix reach, prefix payoff, payoff conservation and D1 start depths passed.'
    atomic_json(out/'metrics.json', results)
    atomic_json(out/'progress.json', dict(status='complete', seconds=results['seconds']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('b', 'suffix', 'm', 'r', 'out'): p.add_argument('--'+name, required=True)
    p.add_argument('--games', type=int, default=65536)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--seed', type=int, default=2026102511)
    p.add_argument('--modes', nargs='+', choices=['fixed', 'free'], default=['fixed', 'free'])
    main(p.parse_args())
