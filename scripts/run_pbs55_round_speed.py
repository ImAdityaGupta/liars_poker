"""Finite real-round speed/quality comparison; original training stays paused."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, copy, gc, json, math, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree
from scripts.pbs55_runtime import game55, new_model, TargetEngine, TrainingSearch, Opponent55
from scripts.pbs_value_speed import CompactTargetEngine
from scripts.pbs_compact_runtime import SharedCompactValue, SharedMassTree, SharedCompactEngine, SharedCompactSearch, SharedCompactDispatch
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.pbs_claim_order_collection import collect
from scripts.pbs30_training import fit
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs55_speed import inputs, audit
from scripts.run_pbs30 import atomic_json, save


def clean():
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def benchmark(net, data, last, actor, batch, updates, kind):
    tree_class = SharedMassTree if kind in ('shared', 'shared_full') else Tree
    tree = tree_class(net.deal, net.truth, last, actor, depth=2)
    x, y = inputs(data, last, actor, batch, net.deal.device)
    cls = {'wide': TargetEngine, 'compact': CompactTargetEngine,
           'shared': SharedCompactEngine, 'shared_full': TargetEngine}[kind]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); started = time.perf_counter()
    engine = cls(tree, net, batch, True, True)
    torch.cuda.synchronize(); setup = time.perf_counter()-started
    draws = torch.linspace(1, updates, batch, device=x.device).long()
    times = []
    for _ in range(2):
        torch.cuda.synchronize(); started = time.perf_counter()
        result = engine.run(x, y, updates, draws)
        torch.cuda.synchronize(); times.append(time.perf_counter()-started)
    root_edges = tree.levels[0]['edges']
    output = [v.cpu() for v in result['values']]+[result['sampled_policy'][:, root_edges].cpu()]
    report = dict(kind=kind, last=last, actor=actor, batch=batch, updates=updates,
        seconds=min(times), repeats=times, setup_seconds=setup,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        ms_root_update=1000*min(times)/batch/updates)
    del engine, result, tree; clean()
    return report, output


def main(a):
    import fcntl
    source, out, previous = Path(a.source), Path(a.out), Path(a.previous)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out/'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(
        config=vars(a), benchmarks=[], comparisons=[], rounds=[], evaluations=[])
    def log(**kw):
        event = dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        print(json.dumps(event), flush=True)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        atomic_json(out/'status.json', event)
        atomic_json(summary_path, summary)
        atomic_json(source/'round_speed_experiment.json', dict(status=event, summary=summary))
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (source/'PAUSE').exists(), 'Original training must remain paused'
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        torch.manual_seed(a.seed)
        checkpoint = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
        rnd = checkpoint['active']['round']
        assert rnd == 59, f'Unexpected source round {rnd}'
        summary['source_round'] = rnd
        data = torch.load(source/f'targets{rnd:04d}.pt', map_location='cpu', weights_only=True)
        d, t, c = game55('cuda')
        compact_state = torch.load(previous/'compact616.pt', map_location='cpu', weights_only=True)
        net = SharedCompactValue(d, t, c).to(d.device).eval()
        net.load_state_dict(compact_state['model'])
        if 'verified' not in summary:
            for last, actor in [(8, 0), (32, 0), (56, 0), (32, 1)]:
                log(kind='matched_512_update_check', last=last, actor=actor)
                ordinary, ref = benchmark(net, data, last, actor, 8, 512, 'compact')
                shared_full, both = benchmark(net, data, last, actor, 8, 512, 'shared_full')
                fast, got = benchmark(net, data, last, actor, 8, 512, 'shared')
                for u, v in zip(both, got):
                    torch.testing.assert_close(u, v, rtol=0, atol=0)
                err = torch.cat([(u-v).flatten() for u, v in zip(ref[:2], got[:2])])
                comparison = dict(last=last, actor=actor, compact=ordinary, shared_full=shared_full,
                    optimized=fast, unused_seat_backup_bitwise=True,
                    shared_mass_target_rmse=float(err.square().mean().sqrt()),
                    shared_mass_target_max_error=float(err.abs().max()),
                    shared_mass_sampled_root_tv=float((ref[2]-got[2]).abs().sum(1).mean()/2),
                    speedup=ordinary['seconds']/fast['seconds'])
                summary['comparisons'].append(comparison)
                log(kind='matched_check_complete', **comparison)
            summary['verified'] = True
        if 'selected_batch' not in summary:
            for batch in (8, 16, 32, 64, 128):
                failed = False
                for last in (8, 32, 56):
                    if any(z['batch'] == batch and z['last'] == last for z in summary['benchmarks']): continue
                    log(kind='batch_sweep', batch=batch, last=last)
                    try:
                        row, _ = benchmark(net, data, last, 0, batch, 64, 'shared')
                    except torch.OutOfMemoryError:
                        clean(); row = dict(batch=batch, last=last, oom=True); failed = True
                    summary['benchmarks'].append(row)
                    log(kind='batch_result', result=row)
                    if failed: break
                if failed: break
            # Include padding and graph creation for the observed group counts.
            counts = []
            for last in data['last'].unique().tolist():
                if last < 0 or last >= 68: continue
                for actor in (0, 1):
                    n = int(((data['last'] == last) & (data['actor'] == actor)).sum())
                    if n:
                        counts.append((last, max(1, math.ceil(n*a.episodes/640))))
            choices = []
            for batch in (8, 16, 32, 64, 128):
                rows = [z for z in summary['benchmarks'] if z['batch'] == batch and not z.get('oom')]
                if len(rows) != 3: continue
                predicted = 0.
                for last, n in counts:
                    r = min(rows, key=lambda z: abs(z['last']-last))
                    predicted += r['setup_seconds']+math.ceil(n/batch)*r['seconds']*8
                choices.append(dict(batch=batch, predicted_collection_seconds=predicted))
            summary['batch_predictions'] = choices
            summary['selected_batch'] = min(choices, key=lambda z: z['predicted_collection_seconds'])['batch']
            log(kind='fixed_batch_selected', batch=summary['selected_batch'], predictions=choices,
                note='One fixed numerical batch for all non-opening roots; no request-dependent policy')
        del net; clean()
        for name in ('wide', 'compact_shared'):
            folder = out/name; folder.mkdir(exist_ok=True)
            net = new_model(d, t, c) if name == 'wide' else SharedCompactValue(d, t, c).to(d.device)
            net.load_state_dict(checkpoint['model'] if name == 'wide' else compact_state['model'])
            if name == 'wide': net.chunk = 32768
            optimizer = torch.optim.Adam(net.parameters(), lr=.00015)
            if name == 'wide': optimizer.load_state_dict(checkpoint['optimizer'])
            replay = list(checkpoint['replay'])[-4:]
            completed = 0
            if (folder/'checkpoint.pt').exists():
                state = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
                net.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
                replay, completed = state['replay'], state['round']
                del state
            batch = 8 if name == 'wide' else summary['selected_batch']
            cls = TrainingSearch if name == 'wide' else SharedCompactSearch
            search = cls(d, t, net, canonical_batch=batch)
            for r in range(completed+1, a.rounds+1):
                if (out/'PAUSE').exists(): log(kind='paused_at_round_boundary'); return
                torch.manual_seed(a.seed+1009*r)
                net.eval(); search.clear(); clean()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize(); started = time.perf_counter()
                log(kind='round_collection_start', variant=name, round=r, episodes=a.episodes, updates=512, batch=batch)
                def stage_log(**kw): log(variant=name, round=r, **kw)
                fresh, col = collect(search, a.episodes, 512, stage_log)
                search.clear(); replay = (replay+[fresh])[-4:]
                fitted = fit(net, optimizer, replay, a.fit_steps, 1024, .00015, stage_log)
                torch.cuda.synchronize(); train_seconds = time.perf_counter()-started
                save_start = time.perf_counter()
                save(folder/f'round{r:03d}.pt', dict(model=net.state_dict(), round=r,
                    architecture=name, width=512, batch=batch, source_round=rnd))
                save(folder/'checkpoint.pt', dict(model=net.state_dict(), optimizer=optimizer.state_dict(),
                    replay=replay, round=r, source_round=rnd, architecture=name, batch=batch))
                record = dict(variant=name, round=r, collection=col, fit=fitted,
                    training_seconds=train_seconds, save_seconds=time.perf_counter()-save_start,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30, batch=batch)
                summary['rounds'].append(record)
                log(kind='round_complete', **record)
            search.clear(); del search, net, optimizer, replay; clean()
        if a.eval_games:
            coeff = checkpoint['calibration']['coefficients'] if checkpoint.get('calibration') else None
            opponent = Opponent55()
            for name in ('wide', 'compact_shared'):
                if any(e['variant'] == name for e in summary['evaluations']): continue
                net = new_model(d, t, c) if name == 'wide' else SharedCompactValue(d, t, c).to(d.device)
                saved = torch.load(out/name/f'round{a.rounds:03d}.pt', map_location='cpu', weights_only=True)
                net.load_state_dict(saved['model']); net.eval()
                if name == 'wide': net.chunk = 32768
                cls = DispatchSearch if name == 'wide' else SharedCompactDispatch
                search = cls(d, t, net, canonical_batch=saved['batch'])
                log(kind='fixed_opponent_evaluation_start', variant=name, games_per_seat=a.eval_games,
                    note='Short quality screen, not a claim of equal strength or exploitability')
                result = evaluate_claim_order(search, opponent, a.eval_games,
                    lambda **kw: log(variant=name, **kw), seed=a.seed+7000001, coefficients=coeff)
                atomic_json(out/name/'evaluation.json', result)
                summary['evaluations'].append(dict(variant=name, seconds=result['seconds'],
                    seats=result['seats'], games_per_seat=a.eval_games, seed=result['seed']))
                search.clear(); del search, net; clean()
                log(kind='fixed_opponent_evaluation_complete', variant=name, seats=result['seats'], seconds=result['seconds'])
            ref = json.loads((out/'wide/evaluation.json').read_text())
            candidate = json.loads((out/'compact_shared/evaluation.json').read_text())
            paired = []
            for seat in (0, 1):
                def scores(z):
                    raw = np.asarray(z['scores'][seat])
                    return raw if coeff is None else raw+np.asarray(z['controls'][seat])@np.asarray(coeff[seat])
                delta = scores(candidate)-scores(ref)
                mean = 100*float(delta.mean()); rad = 196*float(delta.std(ddof=1))/math.sqrt(len(delta))
                paired.append(dict(seat=seat, delta_pp=mean, ci95=[mean-rad, mean+rad], trajectories=len(delta)))
            summary['paired_quality'] = paired
        totals = {}
        for name in ('wide', 'compact_shared'):
            records = [r for r in summary['rounds'] if r['variant'] == name]
            totals[name] = dict(rounds=len(records), seconds=sum(r['training_seconds']+r['save_seconds'] for r in records),
                collection_seconds=sum(r['collection']['seconds'] for r in records),
                fitting_seconds=sum(r['fit']['seconds'] for r in records),
                targets=sum(r['collection']['targets'] for r in records), episodes=a.episodes*len(records))
        summary['totals'] = totals
        summary['whole_round_speedup'] = totals['wide']['seconds']/totals['compact_shared']['seconds']
        log(kind='finite_comparison_complete_main_training_paused', totals=totals,
            speedup=summary['whole_round_speedup'], paired_quality=summary.get('paired_quality'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='artifacts/pbs55_20261105/main')
    p.add_argument('--previous', default='artifacts/pbs55_speed_20261107')
    p.add_argument('--out', default='artifacts/pbs55_round_speed_20261107')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--episodes', type=int, default=128)
    p.add_argument('--fit-steps', type=int, default=2000)
    p.add_argument('--eval-games', type=int, default=256)
    p.add_argument('--seed', type=int, default=570271)
    a = p.parse_args()
    try: main(a)
    except Exception:
        event = dict(kind='failed', error=traceback.format_exc(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        atomic_json(Path(a.out)/'status.json', event)
        old = Path(a.source)/'round_speed_experiment.json'
        payload = json.loads(old.read_text()) if old.exists() else {}
        payload['status'] = event; atomic_json(old, payload)
        raise
