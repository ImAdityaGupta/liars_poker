"""Finite specialized depth-two / frozen-hybrid initialization pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, json, math, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_compact_runtime import SharedCompactValue, SharedMassTree, SharedCompactEngine
from scripts.pbs_two_action import TwoActionEngine, TwoActionSearch
from scripts.run_pbs55_speed import inputs
from scripts.run_pbs30 import atomic_json
from scripts.pbs69_claim_order_eval import evaluate_claim_order


def clean(): gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def benchmark(net, data, last, actor, batch, updates, direct, values=True):
    tree = SharedMassTree(net.deal, net.truth, last, actor, depth=2)
    x, y = inputs(data, last, actor, batch, net.deal.device)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
    engine = (TwoActionEngine if direct else SharedCompactEngine)(tree, net, batch, values, True)
    torch.cuda.synchronize(); setup = time.perf_counter()-start
    timings = []; draws = torch.full((batch,), updates, device=x.device, dtype=torch.long)
    for _ in range(2):
        torch.cuda.synchronize(); start = time.perf_counter()
        result = engine.run(x, y, updates, draws)
        torch.cuda.synchronize(); timings.append(time.perf_counter()-start)
    p = result['sampled_policy'][:, tree.levels[0]['edges']].cpu()
    vals = [v.cpu() for v in result['values']]
    mass = x*(y@net.deal.T) if actor == 0 else y*(x@net.deal)
    marginal = (mass/mass.sum(-1, keepdim=True).clamp_min(1e-30)).cpu()
    report = dict(method='direct' if direct else 'generic', last=last, actor=actor,
        batch=batch, updates=updates, targets=values, seconds=min(timings), repeats=timings,
        setup_seconds=setup, ms_root_update=1000*min(timings)/batch/updates,
        peak_gib=torch.cuda.max_memory_allocated()/2**30)
    del engine, result, tree; clean()
    return report, (p, vals, marginal)


def main(a):
    import fcntl
    out, source = Path(a.out), Path(a.source); out.mkdir(parents=True, exist_ok=True)
    summary_path = out/'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(
        config=vars(a), timings=[], sweep=[], evaluations=[], paired=[])
    def log(**kw):
        event = dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        print(json.dumps(event), flush=True)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        atomic_json(out/'status.json', event); atomic_json(summary_path, summary)
        atomic_json(source/'two_action_experiment.json', dict(status=event, summary=summary))
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (source/'PAUSE').exists()
        torch.set_num_threads(1); torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('high')
        d, t, c = game55('cuda')
        net = SharedCompactValue(d, t, c).to(d.device).eval()
        saved = torch.load('artifacts/pbs55_speed_20261107/compact616.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(saved['model']); del saved
        data = torch.load(source/'targets0059.pt', map_location='cpu', weights_only=True)
        if not summary.get('timing_complete'):
            for last, actor, values in [(8, 0, True), (32, 0, True), (56, 0, True), (32, 1, True), (8, 0, False)]:
                if any(z['last']==last and z['actor']==actor and z['targets']==values for z in summary['timings']): continue
                log(kind='paired_solver_timing', last=last, actor=actor, targets=values)
                ref, (rp, rv, m) = benchmark(net, data, last, actor, 8, 512, False, values)
                fast, (fp, fv, _) = benchmark(net, data, last, actor, 8, 512, True, values)
                delta = torch.cat([(u-v).flatten() for u, v in zip(rv, fv)])
                result = dict(last=last, actor=actor, targets=values, generic=ref, direct=fast,
                    speedup=ref['seconds']/fast['seconds'], target_rmse=float(delta.square().mean().sqrt()),
                    sampled_root_tv=float(((rp-fp).abs().sum(1)*m).sum(1).mean()/2))
                assert torch.isfinite(fp).all() and (fp>=0).all()
                summary['timings'].append(result); log(kind='paired_solver_result', result=result)
            for batch in (8, 16, 32, 64, 128):
                for last in (8, 32, 56):
                    if any(z['batch']==batch and z['last']==last for z in summary['sweep']): continue
                    log(kind='direct_batch_sweep', batch=batch, last=last)
                    try: record, _ = benchmark(net, data, last, 0, batch, 128, True)
                    except torch.OutOfMemoryError:
                        clean(); record = dict(batch=batch, last=last, oom=True)
                    summary['sweep'].append(record); log(kind='direct_batch_result', result=record)
                    if record.get('oom'): break
                if any(z.get('oom') and z['batch']==batch for z in summary['sweep']): break
            summary['timing_complete'] = True; log(kind='timing_complete')
        if a.extend_late_batches:
            for batch in (256, 512, 1024):
                if any(z['batch']==batch and z['last']==56 for z in summary['sweep']):continue
                log(kind='extended_late_batch_sweep',batch=batch,last=56)
                try:record,_=benchmark(net,data,56,0,batch,128,True)
                except torch.OutOfMemoryError:
                    clean();record=dict(batch=batch,last=56,oom=True)
                summary['sweep'].append(record);log(kind='direct_batch_result',result=record)
                if record.get('oom'):break
        if a.benchmark_only:
            log(kind='benchmark_complete_main_training_paused'); return
        checkpoint = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
        coefficients = checkpoint['calibration']['coefficients']; del checkpoint; clean()
        opponent = Opponent55()
        # Hold numerical batch at eight for the first policy comparison. Capacity
        # sweep is reported separately; do not change policies with request size.
        variants = [('cold512', 512, None), ('hybrid15_128', 128, 15),
                    ('hybrid15_512', 512, 15), ('hybrid1_512', 512, 1)]
        for name, updates, strength in variants:
            if any(z['variant']==name for z in summary['evaluations']): continue
            search = TwoActionSearch(d, t, net, canonical_batch=8,
                opponent=opponent if strength is not None else None, strength=strength or 0)
            log(kind='match_start', variant=name, updates=updates, strength=strength, games_per_seat=a.games)
            def progress(**kw): log(variant=name, **kw)
            result = evaluate_claim_order(search, opponent, a.games, progress, updates=updates,
                seed=a.seed+7000001, coefficients=coefficients)
            atomic_json(out/(name+'_evaluation.json'), result)
            summary['evaluations'].append(dict(variant=name, updates=updates, strength=strength,
                seconds=result['seconds'], search_queries=result['search_queries'], seats=result['seats']))
            if strength is not None:
                baseline = json.loads((out/'cold512_evaluation.json').read_text())
                pairs = []
                for s in (0, 1):
                    scores = lambda z: np.asarray(z['scores'][s])+np.asarray(z['controls'][s])@np.asarray(coefficients[s])
                    delta = scores(result)-scores(baseline)
                    mean = 100*float(delta.mean()); radius = 196*float(delta.std(ddof=1))/math.sqrt(len(delta))
                    pairs.append(dict(seat=s, delta_pp=mean, ci95=[mean-radius, mean+radius]))
                summary['paired'].append(dict(variant=name, seats=pairs))
            search.clear(); del search; clean()
            log(kind='match_complete', variant=name, result=summary['evaluations'][-1])
        log(kind='finite_pilot_complete_main_training_paused')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='artifacts/pbs55_20261105/main')
    p.add_argument('--out', default='artifacts/pbs55_two_action_20261107')
    p.add_argument('--seed', type=int, default=570401)
    p.add_argument('--games', type=int, default=256)
    p.add_argument('--benchmark-only', action='store_true')
    p.add_argument('--extend-late-batches', action='store_true')
    a = p.parse_args()
    try: main(a)
    except Exception:
        status = dict(kind='failed', error=traceback.format_exc(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        atomic_json(Path(a.out)/'status.json', status)
        path = Path(a.source)/'two_action_experiment.json'
        payload = json.loads(path.read_text()) if path.exists() else {}; payload['status'] = status
        atomic_json(path, payload); raise
