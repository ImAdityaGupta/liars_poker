"""Serialized range-evaluation validation/tuning. Resume precision queue in launcher."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import json
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch, evaluate_batched
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json
from scripts.run_pbs30_eval_precision import REFERENCE


def main(a):
    folder = Path(a.out)
    dest = folder/'range_eval'
    dest.mkdir(exist_ok=True)
    state = dict(kind='waiting_for_evaluator_lock', results=[])
    atomic_json(dest/'summary.json', state)
    print('Waiting for current completed-job boundary', flush=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        context = dict(round=61, label='range_benchmark')
        def log(**kw):
            event = dict(context, **kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            print(json.dumps(event), flush=True)
            atomic_json(dest/'status.json', event)
            atomic_json(folder/'status.json', event)
            with (dest/'events.jsonl').open('a') as f:
                f.write(json.dumps(event)+'\n')
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('high')
        torch.manual_seed(192)
        d, t, c = game30('cuda')
        net = new_model(d, t, c)
        net.chunk = 65536
        net.load_state_dict(torch.load(folder/'round0061.pt', map_location='cuda', weights_only=False)['model'])
        search = EvaluationSearch(d, t, net, leaf_budget=262144)
        def run(label, method, n, batch, opponent=REFERENCE, cap=1200):
            context['label'] = label
            search.clear()
            log(kind='range_benchmark_start', method=method, batch=batch, requested=n, opponent=opponent)
            state.update(kind='running', current=label)
            atomic_json(dest/'summary.json', state)
            fn = evaluate_ranges if method == 'range' else evaluate_batched
            extra = dict(paired_terminal=True) if method == 'range' else {}
            result = fn(search, 512, 128 if opponent == 'd1' else 1, n, cap, log,
                        seed=810421, batch=batch, opponent=opponent, **extra)
            result.update(label=label, method=method)
            result['complete'] = all(s and s['games'] == n for s in result['seats'])
            count = sum(s['games'] for s in result['seats'] if s)
            result['trajectories_per_second'] = count/result['seconds']
            if method == 'range':
                for s in result['seats']:
                    if s and s['variance']:
                        p = s['win_percent']/100
                        s['variance_reduction_factor'] = p*(1-p)/s['variance']
            state['results'].append(result)
            atomic_json(dest/(label+'.json'), result)
            atomic_json(dest/'summary.json', state)
            log(kind='range_benchmark_complete', result=result)
            return result
        # Same target, unchanged search settings. Test high batches as well.
        run('binary_1024', 'binary', 1024, 1024)
        for batch in (1024, 2048, 4096):
            run('range_'+str(batch), 'range', batch, batch)
        completed = [r for r in state['results'] if r['method']=='range' and r['complete']]
        if not completed:
            raise RuntimeError('No range batch completed')
        # Same marginal estimator; pick throughput, not a lucky sample variance.
        best = max(completed, key=lambda r:r['trajectories_per_second'])['batch']
        state['selected_batch'] = best
        atomic_json(dest/'summary.json', state)
        # D1 is separately capped: this includes construction, not just cached play.
        run('range_d1_512', 'range', 512, min(best, 256), opponent='d1', cap=1800)
        state.update(kind='complete', current=None)
        atomic_json(dest/'summary.json', state)
        base = json.loads((folder/'summary.json').read_text())
        training = next(r for r in base['training'] if r['round']==61)
        for r in state['results']:
            if r['method']=='range' and not any(e['label']==r['label'] for e in base['evaluations']):
                base['evaluations'].append(dict(r, round=61, training_seconds=training['training_seconds']))
        atomic_json(folder/'summary.json', base)
        log(kind='range_benchmark_all_complete', selected_batch=best)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='artifacts/pbs30_20261104/main')
    args = parser.parse_args()
    try:
        main(args)
    except Exception:
        dest = Path(args.out)/'range_eval'
        dest.mkdir(exist_ok=True)
        atomic_json(dest/'failure.json', dict(error=traceback.format_exc()))
        raise
    finally:
        pause = Path(args.out)/'PAUSE_PRECISION'
        if pause.exists() and pause.read_text().strip()=='range_eval_benchmark':
            pause.unlink()
