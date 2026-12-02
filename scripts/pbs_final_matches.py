"""Resumable final matches with reports safe for out-of-order completion.

Keep pbs_final_evaluate frozen: its hash is part of the saved opening identity.
This orchestration preserves existing players, seeds, scorer and controls, and
adds frozen opponents through a separate evaluation manifest.
"""
import argparse
import math
from scripts.pbs_continuation_study import OUT, ROOT, read, atomic, event, sha
from scripts.pbs_final_study import FINAL, identity

OPPONENTS = ('H152', 'G50', 'G100', 'G0', 'A011')
A011_POOL = 128


def task(name, seat, index):
    # Append new opponents without changing either existing seed stream.
    num = OPPONENTS.index(name)
    return dict(left='FINAL', right=name, seat=seat, index=index,
                seed=2026112700+num*10000019+seat*1000003+index*1009)


def preflight():
    import json
    from scripts import run_pbs_frozen_matrix as q
    from scripts.focus_pbs_frozen_matrix import install_g0, G0_OUT
    old = q.manifest()
    install_g0(q)
    assert read(q.OUT/'smoke.json').get('passed')
    assert read(G0_OUT/'smoke.json').get('passed')
    assert identity() == read(FINAL/'opening/complete.json')['identity']
    value = dict(version=1, policy=identity(), opponents=list(OPPONENTS),
                 opponent_manifest=old, g0_manifest=read(G0_OUT/'manifest.json'),
                 a011_pool=A011_POOL, a011_updates=4096,
                 controls='H152 rollouts1024 coefficient1;256 retained',
                 execution='private linear A011 iterate retained through its block')
    value = json.loads(json.dumps(value))
    dest = FINAL/'matches/extended_manifest.json'
    previous = read(dest)
    if previous:
        assert previous == value, 'Extended matchup identity changed'
    else:
        atomic(dest, value)
    for name in OPPONENTS:
        result = FINAL/f'matches/{name}/result.json'
        if not result.exists():
            atomic(result, dict(opponent=name, n=0, completed=[0,0], requested=64,
                                complete=False, queued=True, identity=value['policy']))
    return value


def prepared_subset(prepared, tasks):
    lookup = {seed: i for i, seed in enumerate(prepared['seeds'])}
    ids = [lookup[r['seed']] for r in tasks]
    return {key: [prepared[key][i] for i in ids] for key in ('blocks', 'prefixes', 'seeds')}


def cached_a011(begin, legacy, policies):
    import gc
    import hashlib
    import json
    import numpy as np
    import torch
    from scripts.pbs_frozen_matches import prepare_openings
    from scripts.run_pbs_frozen_matrix import compress, decompress
    tasks = [task('A011', s, i) for i in range(begin, begin+A011_POOL) for s in (0, 1)]
    manifest = read(FINAL/'matches/extended_manifest.json')
    key = hashlib.sha256(json.dumps(dict(manifest=manifest, tasks=tasks), sort_keys=True).encode()).hexdigest()
    path = FINAL/f'a011_opening_cache/{key}.pt.zst'
    if path.exists():
        event(stage='loading_a011_cached_opening', begin=begin, trajectories=len(tasks))
        saved = decompress(path)
        assert saved['key'] == key
        prepared = saved['prepared']
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        us = np.stack([np.random.default_rng(r['seed']).random((policies.t.shape[-1]+1, 2)) for r in tasks])
        event(stage='preparing_a011_opening_pool', begin=begin, trajectories=len(tasks))
        prepared = prepare_openings(tasks, us, legacy, policies, lambda **v: event(**v))
        compress(path, dict(key=key, prepared=prepared))
        event(stage='saved_a011_opening_pool', begin=begin, bytes=path.stat().st_size)
    assert prepared['seeds'] == [r['seed'] for r in tasks]
    legacy.clear();gc.collect();torch.cuda.empty_cache()
    return prepared


def extended_smoke(policies, d, t):
    """Exercise the new FINAL/A011 combination before using production draws."""
    import io
    import numpy as np
    import torch
    from scripts.pbs_frozen_matches import prepare_openings, evaluate
    from scripts.validate_pbs_frozen_matrix import ZeroControls
    fingerprint = sha(FINAL/'matches/extended_manifest.json')
    dest = FINAL/'matches/extended_smoke.json'
    previous = read(dest)
    if previous:
        assert previous.get('passed') and previous['manifest_sha'] == fingerprint
        return
    event(stage='extended_match_smoke', note='Two engineering games; excluded from production scores')
    legacy = policies.legacy(smoke=True)
    tasks = [dict(task('A011', s, 0), seed=2026112790+s) for s in (0, 1)]
    us = np.stack([np.random.default_rng(r['seed']).random((t.shape[-1]+1, 2)) for r in tasks])
    prepared = prepare_openings(tasks, us, legacy, policies, lambda **v: event(**v))
    memory = io.BytesIO();torch.save(prepared, memory);memory.seek(0)
    restored = torch.load(memory, map_location='cpu', weights_only=False)
    for a, b in zip(prepared['blocks'], restored['blocks']):
        assert a.records.keys() == b.records.keys()
        for h, (cols, p, belief) in a.records.items():
            cc, pp, bb = b.records[h]
            assert np.array_equal(cols, cc)
            torch.testing.assert_close(p, pp, atol=0, rtol=0)
            torch.testing.assert_close(belief, bb, atol=0, rtol=0)
    rows = []
    evaluate(tasks, policies, d, t, ZeroControls(), rows.append, lambda **v: event(**v),
             legacy=legacy, prepared=restored)
    assert len(rows) == 2 and all(np.isfinite(r['score']) for r in rows)
    # G0/G100 reuse the exact same saved opening; their later gadgets differ.
    for seat in (0, 1):
        assert policies['G0'][seat].opening.plan is policies['G100'][seat].opening.plan
    atomic(dest, dict(passed=True, manifest_sha=fingerprint, games=2,
                     cached_blocks_identical=True, g0_g100_opening_shared=True))
    legacy.clear()


def summary(pools, ident, name, games, stat):
    # Score only complete fixed cohorts, not the paths that happened to finish
    # quickly. Never assume len(pool) means indices 0..len(pool)-1 are present.
    prefix = 0
    while prefix < games and all(prefix in p for p in pools):
        prefix += 1
    n = games if prefix == games else prefix // 8 * 8
    result = dict(opponent=name, n=n, completed=[len(p) for p in pools],
                  requested=games, complete=prefix == games, identity=ident)
    if n:
        scores = [stat([p[i]['controlled'] for i in range(n)]) for p in pools]
        balanced = sum(s['win_percent'] for s in scores) / 2
        half = math.hypot(*(s['half_pp'] for s in scores)) / 2 if n > 1 else None
        result.update(scores=scores, balanced=balanced,
                      ci95=[balanced-half, balanced+half] if half is not None else None)
    return result


def targets(first, forever=False):
    assert first > 0 and first % 8 == 0
    yield first
    while forever:
        first += 64
        yield first


def matches(games, forever=False, opponents=None):
    import torch
    from scripts.pbs_final_evaluate import players
    from scripts import run_pbs_frozen_matrix as q
    from scripts.focus_pbs_frozen_matrix import install_g0
    from scripts.pbs_frozen_matches import evaluate
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.run_pbs_frozen_matrix import stat
    opponents = tuple(opponents or OPPONENTS)
    assert opponents and len(set(opponents)) == len(opponents)
    assert set(opponents).issubset(OPPONENTS)
    with torch.no_grad():
        preflight()
        ident = identity()
        d, t, net, ps = players()
        Policies = install_g0(q)
        policies = Policies(lambda **v: event(**v))
        policies.players['FINAL'] = ps
        control = HybridRolloutControls(policies.hybrid, t, counts=(256, 1024),
                                        seed=2026112700, inference_rows=16384)
        panels = {name: [{}, {}] for name in opponents}
        for name in panels:
            for seat in (0, 1):
                for p in (FINAL/f'matches/{name}/records').glob(f'p{seat+1}_*.json'):
                    r = read(p)
                    assert r['seat'] == seat and r['right'] == name and r['left'] == 'FINAL'
                    assert r['index'] not in panels[name][seat]
                    panels[name][seat][r['index']] = r

        def publish(name):
            result = summary(panels[name], ident, name, games, stat)
            result['indefinite_topups'] = forever
            atomic(FINAL/f'matches/{name}/result.json', result)

        def save(row):
            name, seat, index = row['right'], row['seat'], row['index']
            dest = FINAL/f'matches/{name}/records/p{seat+1}_{index:07d}.json'
            assert not dest.exists()
            atomic(dest, row)
            panels[name][seat][index] = row
            publish(name)

        for name in panels:
            publish(name)
        legacy = None
        opening_pool = None
        opening_begin = None
        for games in targets(games, forever):
            context = dict(target_per_seat=games, indefinite=forever)
            event(stage='final_matchup_cycle', **context)
            for name in panels:
                publish(name)
            for start in range(0, games, 8):
                tasks = []
                for name in panels:
                    for seat in (0, 1):
                        for index in range(start, min(start+8, games)):
                            if index in panels[name][seat]:
                                continue
                            tasks.append(task(name, seat, index))
                if not tasks:
                    continue
                context.update(cohort_start=start, cohort_end=min(start+8,games))
                def log(**v):
                    event(**{**context, **v})
                control.generator.manual_seed(2026112700+start*101)
                fixed = [r for r in tasks if r['right'] != 'A011']
                private = [r for r in tasks if r['right'] == 'A011']
                if fixed:
                    context['opponents'] = list(dict.fromkeys(r['right'] for r in fixed))
                    log(stage='fixed_matchup_batch', trajectories=len(fixed))
                    evaluate(fixed, policies, d, t, control, save, log)
                if private:
                    context['opponents'] = ['A011']
                    if legacy is None:
                        extended_smoke(policies, d, t)
                        legacy = policies.legacy()
                    begin = start // A011_POOL * A011_POOL
                    if opening_begin != begin:
                        opening_pool = cached_a011(begin, legacy, policies)
                        opening_begin = begin
                    log(stage='a011_matchup_batch', trajectories=len(private))
                    evaluate(private, policies, d, t, control, save, log,
                             legacy=legacy, prepared=prepared_subset(opening_pool, private))
            for name in panels:
                assert all(all(i in p for i in range(games)) for p in panels[name])
                publish(name)
            event(stage='final_matchup_cycle_complete', games=games, indefinite=forever)
        event(stage='final_matches_complete', games=games)


def check():
    import copy
    import random
    import statistics
    from unittest.mock import patch
    from scripts.pbs_continuation_process import running
    saved = dict(pid=123, start='456', command=[])
    live = dict(pid=123, start='456', state='R', command=['python', '-m', 'scripts.fixture'])
    with patch('scripts.pbs_continuation_process.identity', return_value=live):
        assert running(saved, 'scripts.fixture')
        assert not running(saved, 'scripts.other')
        assert not running(dict(saved, start='455'), 'scripts.fixture')
    with patch('scripts.pbs_continuation_process.identity', return_value=dict(live, state='Z')):
        assert not running(saved, 'scripts.fixture')
    def stat(v):
        n = len(v)
        half = 196*statistics.stdev(v)/math.sqrt(n) if n > 1 else None
        return dict(n=n, win_percent=100*statistics.mean(v), half_pp=half)
    # Deliberately complete the highest index first; then shuffle both seats.
    # Restart from a copy after every save, covering sparse on-disk prefixes.
    expected = [{i: dict(controlled=(i+s)/40) for i in range(16)} for s in (0, 1)]
    tasks = [(s, i) for s in (0, 1) for i in range(16)]
    random.Random(71).shuffle(tasks)
    pools = [{}, {}]
    for seat, index in tasks:
        pools[seat][index] = expected[seat][index]
        report = summary(pools, {}, 'fixture', 16, stat)
        assert report['n'] in (0, 8, 16)
        assert all(all(i in p for i in range(report['n'])) for p in pools)
        restored = copy.deepcopy(pools)
        assert summary(restored, {}, 'fixture', 16, stat) == report
    assert report['complete'] and report['n'] == 16
    assert report['scores'] == [stat([p[i]['controlled'] for i in range(16)]) for p in expected]
    assert summary(pools, {}, 'fixture', 64, stat)['n'] == 16
    assert summary([{1: {}}, {1: {}}], {}, 'fixture', 16, stat)['n'] == 0
    assert summary([{}, {}], {}, 'fixture', 16, stat)['n'] == 0
    for num, name in enumerate(('H152', 'G50')):
        for seat in (0, 1):
            assert task(name, seat, 13)['seed'] == 2026112700+num*10000019+seat*1000003+13*1009
    assert len({task(name,s,i)['seed'] for name in OPPONENTS for s in (0,1) for i in range(256)}) == 2560
    fake=dict(seeds=[10,20,30],blocks=['a','b','c'],prefixes=[[],[1],[2]])
    assert prepared_subset(fake,[dict(seed=30),dict(seed=10)])['blocks'] == ['c','a']
    import itertools
    assert list(targets(64)) == [64]
    assert list(itertools.islice(targets(64,True),6)) == [64,128,192,256,320,384]
    frozen = read(FINAL/'opening/complete.json')['identity']
    assert identity() == frozen, 'Reporting repair changed the saved policy identity'
    result = dict(passed=True, out_of_order=True, sparse_restart=True, process_exec_race=True,
                  complete_cohorts_only=True, saved_policy_identity_unchanged=True,
                  legacy_evaluator_sha=sha(ROOT/'scripts/pbs_final_evaluate.py'),
                  reporter_sha=sha(ROOT/'scripts/pbs_final_matches.py'))
    atomic(OUT/'final_checks/match_reporting.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--games', type=int, default=64)
    p.add_argument('--check', action='store_true')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--forever', action='store_true')
    p.add_argument('--opponents', nargs='+', choices=OPPONENTS)
    a = p.parse_args()
    check() if a.check else print(preflight()['opponents']) if a.preflight else matches(a.games, forever=a.forever, opponents=a.opponents)
