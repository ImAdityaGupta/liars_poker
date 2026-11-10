"""Frozen round49 leaf-refresh comparison; paired streams and resumable pools."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_leaf_refresh import RefreshSearch
from scripts.benchmark_pbs_leaf_refresh import benchmark
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_budget_precision import merge_pools, summarize_pools
from scripts.pbs_paired_statistics import paired_difference
from scripts.run_pbs30 import atomic_json


def summarize(records, coefficients):
    evaluations, paired = [], []
    baseline = {r['seed']:r for r in records['4096 / refresh1']}
    for label, rows in records.items():
        if not rows: continue
        item = summarize_pools({rows[0]['updates']:rows}, coefficients)['evaluations'][0]
        item['label'] = label
        evaluations.append(item)
        if label == '4096 / refresh1': continue
        candidate = {r['seed']:r for r in rows}
        common = sorted(set(candidate) & set(baseline))
        if common:
            p = paired_difference(merge_pools([candidate[s] for s in common]),
                                  merge_pools([baseline[s] for s in common]), coefficients)
            p.update(candidate_label=label, baseline_label='4096 / refresh1', games_per_seat=p['seats'][0]['games'])
            paired.append(p)
    return dict(evaluations=evaluations, paired=paired)


def main(a):
    import fcntl
    parent, source, out = Path(a.main), Path(a.source), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((source/'config.json').read_text())
    config = dict(checkpoint=original['checkpoint'], sha256=original['sha256'], round=49,
        baseline=str(source), pool_seeds=original['pool_seeds'], games_per_pool=128,
        games_per_seat=512, batches=[8, 8, 8], coefficients=original['coefficients'],
        opponent=original['opponent'], variants=['4096 / refresh4', '4096 / refresh8'],
        method='alternating CFR+; cache raw conditional neural heads per half-step; fresh masses and zero-sum correction',
        sampling='unchanged linear private draw over all updates; common streams across arms',
        followup='8192 updates if solve benchmark predicts >=1.7x early/middle speed and fixed-budget balanced loss is <=1pp; choose qualifying refresh with smallest loss',
        stopping='four complete paired pools per arm; training remains paused')
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == config
    atomic_json(out/'config.json', config)
    records = {'4096 / refresh1':[]}
    for pool in range(4):
        r = json.loads((source/f'pool_{pool:03d}'/'eval_4096.json').read_text())
        assert r['complete'] and r['seed'] == config['pool_seeds'][pool]
        assert r['opponent'] == config['opponent'] and r['games_per_seat'] == 128
        records['4096 / refresh1'].append(r)
    report = dict(config=config, **summarize(records, config['coefficients']))
    current = {}
    def log(**kw):
        event = {**current, **kw, 'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        report['status'] = event
        for path in (out/'summary.json', parent/'leaf_refresh_comparison.json'):
            atomic_json(path, report)
        atomic_json(out/'status.json', event)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
    log(kind='leaf_refresh_waiting_for_gpu')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (parent/'PAUSE').exists()
        assert json.loads((parent/'status.json').read_text())['kind'] == 'paused'
        checkpoint = Path(config['checkpoint'])
        with checkpoint.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == config['sha256']
        torch.set_num_threads(1); torch.manual_seed(2026110749)
        torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('high')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['round'] == 49 and state['architecture'] == 'compact616_bounded'
        d, t, c = game55('cuda')
        net = BoundedCompactValue(d, t, c).to(d.device).eval()
        net.load_state_dict(state['model']); del state
        if not (out/'benchmark.json').exists():
            log(kind='leaf_refresh_gpu_checks_and_timings')
            b = benchmark(d, t, net, log)
            atomic_json(out/'benchmark.json', b)
        report['benchmark'] = json.loads((out/'benchmark.json').read_text())
        if a.benchmark_only:
            log(kind='leaf_refresh_benchmark_complete_training_paused'); return
        opponent = Opponent55(); assert opponent.tag == config['opponent']
        def arm(updates, refresh, pool):
            label = f'{updates} / refresh{refresh}'
            current.clear(); current.update(label=label, updates=updates, refresh=refresh, pool=pool)
            folder = out/f'refresh{refresh}_updates{updates}'
            folder.mkdir(exist_ok=True); path = folder/f'pool_{pool:03d}.json'
            log(kind='leaf_refresh_pool_start', completed=0, total=256)
            if path.exists(): result = json.loads(path.read_text())
            else:
                search = RefreshSearch(d, t, net, batches=(8, 8, 8), refresh=refresh)
                try:
                    result = evaluate_claim_order(search, opponent, 128, log, updates=updates,
                        seed=config['pool_seeds'][pool], coefficients=config['coefficients'])
                finally:
                    search.clear(); del search; gc.collect(); torch.cuda.empty_cache()
                result['leaf_refresh'] = refresh
                atomic_json(path, result)
            assert result['complete'] and result['leaf_refresh'] == refresh
            assert result['updates'] == updates and result['seed'] == config['pool_seeds'][pool]
            assert result['games_per_seat'] == 128 and result['opponent'] == config['opponent']
            records.setdefault(label, []).append(result)
            report.update(summarize(records, config['coefficients']))
            log(kind='leaf_refresh_pool_complete', completed=256, total=256,
                seconds=result['seconds'], games_per_seat=128*len(records[label]))
        for pool in range(4):
            for refresh in (4, 8): arm(4096, refresh, pool)
        # Timing eligibility is independent of match outcomes. The follow-up
        # is exploratory: comparisons retain CIs and never claim a tuned winner
        # is an unbiased estimate of general improvement.
        timings = report['benchmark']['timings']; eligible = []
        for refresh in (4, 8):
            before = sum(r['seconds'] for r in timings if r['refresh'] == 1 and r['last'] in (8, 35))
            after = sum(r['seconds'] for r in timings if r['refresh'] == refresh and r['last'] in (8, 35))
            pair = next(p for p in report['paired'] if p['candidate_label'] == f'4096 / refresh{refresh}')
            if before/after >= 1.7 and pair['balanced_delta_pp'] >= -1:
                eligible.append((pair['balanced_delta_pp'], before/after, refresh))
        if eligible:
            _, speed, chosen = max(eligible)
            report['followup'] = dict(updates=8192, refresh=chosen, benchmark_speedup=speed,
                note='Exploratory selected follow-up, approximately matched solve cost; actual full-match timing reported')
            log(kind='leaf_refresh_longer_search_selected', **report['followup'])
            for pool in range(4): arm(8192, chosen, pool)
        else:
            report['followup'] = dict(note='No arm met both speed and fixed-budget strength gates; no longer search launched')
        current.clear(); log(kind='leaf_refresh_complete_training_paused')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--main', default='artifacts/pbs55_weighted_overnight_20261107')
    p.add_argument('--source', default='artifacts/pbs55_search_budget_round49_precision_20261107')
    p.add_argument('--out', default='artifacts/pbs55_leaf_refresh_round49_20261107')
    p.add_argument('--benchmark-only', action='store_true')
    a = p.parse_args()
    try: main(a)
    except Exception:
        error = dict(kind='leaf_refresh_failed', error=traceback.format_exc(),
                     utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        atomic_json(out/'failure.json', error); atomic_json(out/'status.json', error)
        for path in (out/'summary.json', Path(a.main)/'leaf_refresh_comparison.json'):
            prior = json.loads(path.read_text()) if path.exists() else {}
            prior['status'] = error; atomic_json(path, prior)
        raise
