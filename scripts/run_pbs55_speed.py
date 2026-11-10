"""Finite, resumable cache/616-input screen on the paused research GPU."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, new_model, TargetEngine
from scripts.pbs18_core import Tree
from scripts.pbs18_block_learning import split_mask
from scripts.pbs30_training import fit
from scripts.pbs_value_speed import CompactValue, CachedTargetEngine
from scripts.run_pbs30 import atomic_json, save


def clean():
    gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def audit(net, data):
    valid = split_mask(data).nonzero().flatten()
    errors, reachable, lasts = [], [], []
    for ix in valid.split(512):
        z = {k: v[ix].to(net.deal.device) for k, v in data.items()}
        pred = net(z['last'], z['x'], z['y'], z['actor'])
        m = net.marginals(z['x'], z['y'])
        errors.append(sum((pred[s]-z[f'v{s}']).square().mean(1) for s in (0, 1))/2)
        reachable.append(sum(((pred[s]-z[f'v{s}']).square()*m[s]).sum(1) for s in (0, 1))/2)
        lasts.append(z['last'])
    e, r, last = torch.cat(errors), torch.cat(reachable), torch.cat(lasts)
    result = dict(rows=len(valid), all=float(e.mean().sqrt()), reachable=float(r.mean().sqrt()))
    for name, mask in [('early', last < 10), ('middle', (last >= 10) & (last < 20)), ('late', last >= 20)]:
        result[name] = float(e[mask].mean().sqrt()) if bool(mask.any()) else None
    return result


@torch.no_grad()
def inputs(data, last, actor, batch, device):
    ids = ((data['last'] == last) & (data['actor'] == actor)).nonzero().flatten()
    if not len(ids): ids = (data['last'] == last).nonzero().flatten()
    if not len(ids): ids = torch.argsort((data['last']-last).abs())[:batch]
    ids = ids[torch.arange(batch) % len(ids)]
    return data['x'][ids].to(device), data['y'][ids].to(device)


@torch.no_grad()
def measure(net, data, last, actor, batch, cached, updates=64, engine_class=None):
    tree = Tree(net.deal, net.truth, last, actor, depth=2)
    x, y = inputs(data, last, actor, batch, net.deal.device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); start = time.perf_counter()
    engine = (engine_class or (CachedTargetEngine if cached else TargetEngine))(tree, net, batch, True, True)
    torch.cuda.synchronize(); setup = time.perf_counter()-start
    engine.run(x, y, 4)
    durations = []
    for _ in range(2):
        torch.cuda.synchronize(); start = time.perf_counter()
        result = engine.run(x, y, updates, torch.linspace(1, updates, batch, device=x.device).long())
        torch.cuda.synchronize(); durations.append(time.perf_counter()-start)
    ix = tree.levels[0]['edges']
    output = dict(values=[v.cpu() for v in result['values']], policy=result['sampled_policy'][:, ix].cpu())
    row = dict(last=last, actor=actor, batch=batch, cached=cached, updates=updates,
               seconds=min(durations), repeats=durations, capture_seconds=setup,
               milliseconds_per_root_update=1000*min(durations)/batch/updates,
               peak_gib=torch.cuda.max_memory_allocated()/2**30)
    del result, engine, tree; clean()
    return row, output


@torch.no_grad()
def components(net, data):
    tree = Tree(net.deal, net.truth, 8, 0, depth=2)
    x, y = inputs(data, 8, 0, 8, net.deal.device)
    p = tree.uniform.expand(8, -1, -1).clone()
    reach = tree.reaches(p, x, y); ids = tree.boundary
    last = tree.lasts[ids].expand(8, -1).reshape(-1)
    xx, yy = (v[:, ids].reshape(-1, tree.h) for v in reach)
    feature = net.features(last, xx, yy, 0)
    def timed(fn):
        for _ in range(3): fn()
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(20): fn()
        torch.cuda.synchronize(); return (time.perf_counter()-start)/20
    parts = dict(rows=len(xx), features_seconds=timed(lambda: net.features(last, xx, yy, 0)),
                 network_and_centering_seconds=timed(lambda: net.from_features(*feature)),
                 full_forward_seconds=timed(lambda: net(last, xx, yy, 0)),
                 reach_seconds=timed(lambda: tree.reaches(p, x, y)))
    prediction = net(last, xx, yy, 0)
    cf = tuple(prediction[s].reshape(8, -1, tree.h) * (reach[1-s][:, ids] @
               (tree.d.T if s == 0 else tree.d)) for s in (0, 1))
    parts['backup_without_network_seconds'] = timed(lambda: tree.backup(p, reach, leaf_values=cf))
    del tree, p, reach, feature, prediction, cf; clean()
    return parts


def main(a):
    import fcntl
    out, source = Path(a.out), Path(a.source)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out/'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(benchmarks=[], fits=[])
    def log(**kw):
        event = dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        print(json.dumps(event), flush=True)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        atomic_json(out/'status.json', event)
        atomic_json(summary_path, summary)
        atomic_json(source/'speed_experiment.json', dict(status=event, summary=summary))
    log(kind='waiting_for_saved_training_boundary')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (source/'PAUSE').exists(): raise RuntimeError('Main experiment must stay paused')
        torch.set_num_threads(1); torch.manual_seed(570113)
        torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('high')
        if 'source_round' not in summary:
            state = json.loads((source/'summary.json').read_text())
            summary['source_round'] = state['active']['round']
        rnd = summary['source_round']
        base = torch.load(source/f'round{rnd:04d}.pt', map_location='cpu', weights_only=True)
        rounds = list(range(max(1, rnd-15), rnd+1))
        records = [torch.load(source/f'targets{r:04d}.pt', weights_only=True) for r in rounds]
        data = {k: torch.cat([r[k] for r in records]) for k in records[0]}
        summary['dataset'] = dict(rounds=rounds, rows=len(data['last']),
            split='canonical PBS hash; identical split for both fresh fits',
            caveat='Bootstrap search labels, not oracle values; original network has seen some of these rows.')
        d, t, c = game55('cuda')
        old = new_model(d, t, c); old.load_state_dict(base['model']); old.chunk = 32768
        summary['original_audit'] = audit(old, data)
        log(kind='baseline_profile', round=rnd, audit=summary['original_audit'])
        if 'components' not in summary:
            summary['components'] = components(old, data); log(kind='component_profile', **summary['components'])
        # Full-length paired solves measure accumulated numerical differences,
        # not just a one-pass prediction comparison.
        if 'cache_parity' not in summary:
            parity = []
            for last, actor in [(8, 0), (32, 0), (56, 0), (32, 1)]:
                reference, ref = measure(old, data, last, actor, 8, False, 512)
                candidate, got = measure(old, data, last, actor, 8, True, 512)
                errors = torch.cat([(x-y).flatten() for x, y in zip(ref['values'], got['values'])])
                item = dict(last=last, actor=actor, baseline=reference, cached=candidate,
                    speedup=reference['seconds']/candidate['seconds'],
                    target_rmse=float(errors.square().mean().sqrt()), target_max_error=float(errors.abs().max()),
                    sampled_root_policy_mean_tv=float((ref['policy']-got['policy']).abs().sum(1).mean()/2))
                parity.append(item); log(kind='cache_512_update_comparison', **item)
            summary['cache_parity'] = parity
        # Same supervised data/budget, fresh initialization for both architectures.
        for name in ('compact616', 'wide_fresh'):
            path = out/f'{name}.pt'
            if path.exists(): continue
            torch.manual_seed(570123)
            net = (CompactValue(d, t, c).to(d.device) if name == 'compact616' else new_model(d, t, c))
            torch.nn.init.zeros_(net.trunk[-1].weight); torch.nn.init.zeros_(net.trunk[-1].bias)
            optimizer = torch.optim.Adam(net.parameters(), lr=.00015)
            log(kind='supervised_fit_start', model=name, steps=8000, input_size=net.trunk[0].in_features)
            result = fit(net, optimizer, [data], 8000, 1024, .00015,
                lambda **kw: log(model=name, **kw), constant_lr=True)
            score = audit(net, data)
            item = dict(model=name, fit=result, heldout=score, parameters=sum(p.numel() for p in net.parameters()))
            summary['fits'].append(item)
            save(path, dict(model=net.state_dict(), architecture=name, width=512, source_round=rnd, audit=score))
            log(kind='supervised_fit_complete', **item)
            del net, optimizer; clean()
        compact = CompactValue(d, t, c).to(d.device).eval()
        compact.load_state_dict(torch.load(out/'compact616.pt', map_location='cpu', weights_only=True)['model'])
        # Sweep well above the production batch8. OOM is logged and terminates
        # only that architecture's upward sweep, not the rest of the experiment.
        for name, net, cached in [('wide_cached', old, True), ('compact616', compact, False)]:
            for batch in (8, 16, 32, 64, 128, 256, 512):
                failed = False
                for last in (8, 32, 56):
                    if any(r.get('model') == name and r['batch'] == batch and r['last'] == last
                           for r in summary['benchmarks']): continue
                    try:
                        log(kind='batch_sweep', model=name, batch=batch, last=last)
                        r, _ = measure(net, data, last, 0, batch, cached, 64)
                        r['model'] = name
                    except torch.OutOfMemoryError:
                        clean(); r = dict(model=name, batch=batch, last=last, oom=True); failed = True
                    summary['benchmarks'].append(r); log(kind='batch_result', **r)
                    if failed: break
                if failed: break
                if batch >= 64:
                    current = [r for r in summary['benchmarks'] if r.get('model') == name
                               and r['batch'] == batch and not r.get('oom')]
                    previous = [r for r in summary['benchmarks'] if r.get('model') == name
                                and r['batch'] == batch//2 and not r.get('oom')]
                    if len(current) == len(previous) == 3:
                        speed = sum(r['milliseconds_per_root_update'] for r in previous) / sum(
                            r['milliseconds_per_root_update'] for r in current)
                        if speed < 1.03:
                            log(kind='batch_sweep_throughput_plateau', model=name, batch=batch, speedup=speed)
                            break
        log(kind='screen_complete_main_training_paused')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='artifacts/pbs55_20261105/main')
    p.add_argument('--out', default='artifacts/pbs55_speed_20261107')
    a = p.parse_args()
    try: main(a)
    except Exception:
        event = dict(kind='failed', error=traceback.format_exc())
        atomic_json(Path(a.out)/'status.json', event)
        atomic_json(Path(a.source)/'speed_experiment.json', dict(status=event))
        raise
