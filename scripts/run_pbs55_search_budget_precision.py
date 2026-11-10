"""Add three independent paired pools to all six round49 search budgets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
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
from scripts.pbs_budget_precision import pool_seeds, summarize_pools
from scripts.run_pbs30 import atomic_json


def main(a):
    import fcntl
    parent, source, out = Path(a.main), Path(a.source), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert (parent / 'PAUSE').exists()
    original = json.loads((source / 'config.json').read_text())
    budgets, size = original['budgets'], original['games_per_seat']
    assert budgets == [128, 256, 512, 1024, 2048, 4096] and size == 128
    seeds = pool_seeds(original['seed'], a.pools)
    coefficients = original['coefficients']
    config = dict(original, games_per_seat=size*a.pools, games_per_pool=size,
                  pool_count=a.pools, pool_seeds=seeds, reuse_from=str(source),
                  pairing='common pools only; same random streams across search budgets',
                  stopping='all four pools per budget; no score-dependent stopping; training stays paused')
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == config, 'Changed resume configuration'
    atomic_json(out / 'config.json', config)
    records = {u:[] for u in budgets}
    completed = set()
    report = dict(config=config, evaluations=[], paired=[], status={})
    current = dict(round=original['round'])

    def refresh():
        report.update(summarize_pools(records, coefficients))
        report['completed_new_pools'] = sum(i > 0 for i, u in completed)
        report['total_new_pools'] = (a.pools-1)*len(budgets)

    def log(**kw):
        event = dict(**current, **kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        report['status'] = event
        atomic_json(out / 'summary.json', report)
        atomic_json(out / 'status.json', event)
        atomic_json(parent / 'search_budget_comparison.json', report)
        with (out / 'events.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)

    def ingest(r, pool, updates):
        assert r['complete'] and r['updates'] == updates and r['seed'] == seeds[pool]
        assert r['games_per_seat'] == size and r['opponent'] == original['opponent']
        assert r['opening_depth'] == original['depth']
        for s in (0, 1):
            assert r['seats'][s]['control_coefficients'] == coefficients[s]
        assert (pool, updates) not in completed
        completed.add((pool, updates))
        records[updates].append(r)

    # Pool zero is the original evaluation, copied without recomputation. Load
    # any later completed pools too, so an interrupted extension resumes safely.
    for pool in range(a.pools):
        folder = out / f'pool_{pool:03d}'
        folder.mkdir(exist_ok=True)
        for updates in budgets:
            path = folder / f'eval_{updates}.json'
            if pool == 0 and not path.exists():
                atomic_json(path, json.loads((source / path.name).read_text()))
            if path.exists():
                ingest(json.loads(path.read_text()), pool, updates)
    refresh()
    log(kind='precision_waiting_for_gpu')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert json.loads((parent / 'status.json').read_text())['kind'] == 'paused'
        checkpoint = Path(original['checkpoint'])
        with checkpoint.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == original['sha256']
        torch.set_num_threads(1)
        torch.manual_seed(original['seed'])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        log(kind='precision_loading_frozen_network')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['round'] == original['round'] and state['architecture'] == 'compact616_bounded'
        d, t, c = game55('cuda')
        net = BoundedCompactValue(d, t, c).to(d.device).eval()
        net.load_state_dict(state['model'])
        del state
        opponent = Opponent55()
        assert opponent.tag == original['opponent']
        started = time.perf_counter()
        for pool in range(1, a.pools):
            for updates in budgets:
                if (pool, updates) in completed:
                    continue
                current.update(pool=pool, updates=updates)
                log(kind='precision_pool_start', completed=0, total=2*size,
                    pool_seed=seeds[pool], target_per_seat=size*a.pools)
                search = BatchedSearch(d, t, net, batches=tuple(original['batches']))
                try:
                    result = evaluate_claim_order(search, opponent, size, log,
                        updates=updates, seed=seeds[pool], coefficients=coefficients)
                finally:
                    search.clear()
                    del search
                    gc.collect()
                    torch.cuda.empty_cache()
                atomic_json(out / f'pool_{pool:03d}' / f'eval_{updates}.json', result)
                ingest(result, pool, updates)
                refresh()
                log(kind='precision_pool_complete', completed=2*size, total=2*size,
                    games_per_seat=sum(r['games_per_seat'] for r in records[updates]),
                    target_per_seat=size*a.pools, seconds=result['seconds'])
        assert all(sum(r['games_per_seat'] for r in rows) == size*a.pools for rows in records.values())
        log(kind='precision_complete_training_paused', seconds=time.perf_counter()-started)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--main', default='artifacts/pbs55_weighted_overnight_20261107')
    p.add_argument('--source', default='artifacts/pbs55_search_budget_round49_extended_20261107')
    p.add_argument('--out', default='artifacts/pbs55_search_budget_round49_precision_20261107')
    p.add_argument('--pools', type=int, default=4)
    args = p.parse_args()
    assert args.pools >= 2
    try:
        main(args)
    except Exception:
        error = dict(kind='precision_failed', error=traceback.format_exc(),
                     utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        atomic_json(out / 'failure.json', error)
        atomic_json(out / 'status.json', error)
        for path in (out / 'summary.json', Path(args.main) / 'search_budget_comparison.json'):
            previous = json.loads(path.read_text()) if path.exists() else {}
            previous['status'] = error
            atomic_json(path, previous)
        raise
