"""Freeze round49 and compare search budgets; leave training paused afterward."""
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
from scripts.pbs55_mixed_collection import BatchedSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_paired_statistics import paired_difference
from scripts.run_pbs30 import atomic_json


def main(a):
    import fcntl
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parent = Path(a.main)
    assert (parent / 'PAUSE').exists(), 'Request safe boundary pause first'
    report = dict(config={}, evaluations=[], paired=[], status={})
    current = dict(round=a.round)

    def publish():
        atomic_json(out / 'summary.json', report)
        if not a.smoke:
            atomic_json(parent / 'search_budget_comparison.json', report)

    def log(**kw):
        event = dict(**current, **kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        report['status'] = event
        publish()
        atomic_json(out / 'status.json', event)
        with (out / 'events.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)

    log(kind='waiting_for_safe_training_pause')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = json.loads((parent / 'status.json').read_text())
        assert status['kind'] == 'paused', status
        checkpoint = parent / f'round{a.round:04d}.pt'
        with checkpoint.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        source = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert source['round'] == a.round and source['spec_hands'] == 246
        assert source['architecture'] == 'compact616_bounded'
        control_state = torch.load('artifacts/pbs55_20261105/main/checkpoint.pt',
                                   map_location='cpu', weights_only=False)
        coefficients = control_state['calibration']['coefficients']
        del control_state
        config = dict(round=a.round, checkpoint=str(checkpoint), sha256=digest,
                      budgets=a.budgets, games_per_seat=a.games, seed=a.seed,
                      opponent=Opponent55.tag, depth=2, batches=[8, 8, 8],
                      coefficients=coefficients, numerical_policy='fixed batch8, alternating CFR+',
                      private_iterates='P(t)=2t/[T(T+1)], same inverse-CDF uniforms across budgets',
                      stopping='fixed trajectory count; research training stays paused',
                      metric='fixed-opponent win rate, not exploitability')
        reuse = Path(a.reuse_from) if a.reuse_from else None
        if reuse:
            previous_config = json.loads((reuse / 'config.json').read_text())
            for key, value in config.items():
                if key != 'budgets':
                    assert previous_config.get(key) == value, f'Cannot reuse mismatched {key}'
            config['reuse_from'] = str(reuse)
        if (out / 'config.json').exists():
            assert json.loads((out / 'config.json').read_text()) == config, 'Changed resume configuration'
        atomic_json(out / 'config.json', config)
        report['config'] = config
        torch.set_num_threads(1)
        torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        log(kind='loading_frozen_network', saved_training_round=status['round'])
        d, t, c = game55('cuda')
        net = BoundedCompactValue(d, t, c).to(d.device).eval()
        net.load_state_dict(source['model'])
        del source
        opponent = Opponent55()
        records = {}
        started = time.perf_counter()
        for updates in a.budgets:
            current['updates'] = updates
            path = out / f'eval_{updates}.json'
            cached = path if path.exists() else reuse / path.name if reuse else path
            if cached.exists():
                result = json.loads(cached.read_text())
                assert result['complete'] and result['updates'] == updates and result['seed'] == a.seed
                if cached != path:
                    atomic_json(path, result)
            else:
                log(kind='evaluation_start', target_per_seat=a.games, completed=0, total=2*a.games)
                search = BatchedSearch(d, t, net, batches=(8, 8, 8))
                try:
                    result = evaluate_claim_order(search, opponent, a.games, log,
                                                  updates=updates, seed=a.seed, coefficients=coefficients)
                finally:
                    search.clear()
                    del search
                    gc.collect()
                    torch.cuda.empty_cache()
                atomic_json(path, result)
            assert result['games_per_seat'] == a.games and result['opponent'] == config['opponent']
            records[updates] = result
            mean = sum(s['win_percent'] for s in result['seats']) / 2
            radius = 98 * math.sqrt(sum(s['standard_error']**2 for s in result['seats']))
            report['evaluations'].append(dict(updates=updates, seats=result['seats'],
                balanced_win_percent=mean, balanced_ci95=[mean-radius, mean+radius],
                seconds=result['seconds'], solve_seconds=result['solve_seconds'],
                opening_seconds=result['opening_seconds'], search_queries=result['search_queries']))
            for earlier in a.budgets:
                if earlier == updates:
                    break
                report['paired'].append(paired_difference(result, records[earlier], coefficients))
            log(kind='budget_complete', completed=2*a.games, total=2*a.games,
                balanced_win_percent=mean, balanced_ci95=[mean-radius, mean+radius],
                seconds=result['seconds'])
        log(kind='comparison_complete_training_paused', seconds=time.perf_counter()-started,
            total_evaluation_seconds=sum(r['seconds'] for r in report['evaluations']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='artifacts/pbs55_search_budget_round49_20261107')
    p.add_argument('--main', default='artifacts/pbs55_weighted_overnight_20261107')
    p.add_argument('--round', type=int, default=49)
    p.add_argument('--games', type=int, default=128)
    p.add_argument('--budgets', type=int, nargs='+', default=[1024, 2048, 4096])
    p.add_argument('--seed', type=int, default=2026110749)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--reuse-from', help='Reuse completed arms after verifying the frozen model and evaluation protocol')
    args = p.parse_args()
    assert args.games >= 2 and args.budgets == sorted(set(args.budgets)) and min(args.budgets) > 0
    try:
        main(args)
    except Exception:
        failure = dict(kind='comparison_failed', error=traceback.format_exc(),
                       utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / 'failure.json', failure)
        atomic_json(out / 'status.json', failure)
        paths = [out / 'summary.json']
        if not args.smoke:
            paths.append(Path(args.main) / 'search_budget_comparison.json')
        for path in paths:
            old = json.loads(path.read_text()) if path.exists() else {}
            old['status'] = failure
            atomic_json(path, old)
        raise
