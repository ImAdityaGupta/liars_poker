"""Finite, resumable GPU screens for compact recursive search. No training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.pbs_rectangular_search import RectEngine, PublicTree, compact_root
from scripts.pbs_recursive_growth import grow_search, FullHandRows, synchronize
from scripts.run_pbs30 import atomic_json

OUT = Path('artifacts/pbs_recursive_20261118')
REPORT = Path('docs/experiments/showdown_rank6/2026-11-18_11-00-00_compact_recursive_half_search.md')


def event(**kw):
    value = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
    OUT.mkdir(parents=True, exist_ok=True); atomic_json(OUT/'status.json', value)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(value)+'\n')
    print(json.dumps(value), flush=True)


def report(text):
    with REPORT.open('a', encoding='utf8') as f:
        f.write('\n### '+time.strftime('%H:%M UTC', time.gmtime())+'\n\n'+text+'\n')


def snapshot_results():
    rows = [json.loads(p.read_text()) for p in sorted((OUT/'cases').glob('*.json'))]
    atomic_json(OUT/'results.json', rows)
    return rows


@torch.no_grad()
def load_position(root, d, t, c):
    if root != 6:
        return torch.load(f'artifacts/pbs_frontier_cost_20261118/root_{root:03d}.pt', map_location='cpu', weights_only=False)
    path = OUT/'support33_16_source.pt'
    if path.exists(): return torch.load(path, map_location='cpu', weights_only=False)
    pos = None
    for file in sorted(Path('artifacts/pbs_handoff_20261118/positions').glob('N006_*.pt')):
        rows = torch.load(file, map_location='cpu', weights_only=False)
        pos = next((r for r in rows if r['last'] == 47), None)
        if pos is not None: break
    if pos is None: raise RuntimeError('Missing saved concentrated-hand example')
    x, y = (pos[k].to(d.device) for k in ('x', 'y'))
    net = HalfCallValue(d, t, c).eval(); net.zero_residual = True
    tree = SelectiveFrontierTree(d, t, 47, 0, base_depth=4)
    engine = SeatHalfEngine(tree, net, 1, graph=True, stable_numerics=True)
    engine.run(x, y, 512, values=False)
    policy = tree.normalize_strategy(engine.sums[0])[0, :int(tree.degrees[0])].T.cpu()
    saved = dict(position=pos, solved=dict(full=dict(root_policy=policy)))
    torch.save(saved, path); return saved


@torch.no_grad()
def run(a):
    d, t, c = setup(); torch.set_num_threads(1)
    if not d.is_cuda: raise RuntimeError('GPU screen must not fall back to CPU')
    manifest = dict(mode=a.mode, device=torch.cuda.get_device_name(), torch=torch.__version__,
        original_jobs='11478,11611,30932,31200 suspended; do not auto-resume', args=vars(a))
    manifest['source_sha256'] = {}
    for file in ('pbs_rectangular_search.py','pbs_recursive_growth.py','run_pbs_recursive_screen.py'):
        data=(Path('scripts')/file).read_bytes(); digest=hashlib.sha256(data).hexdigest()
        dest=OUT/'source'/digest/file;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        manifest['source_sha256'][file]=digest
    atomic_json(OUT/f'manifest_{a.mode}.json', manifest)
    (OUT/'cases').mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.mode == 'smoke':
        for root in (5, 0):
            jobs += [(root, 'legacy2', {}), (root, 'rect2', dict(passes=0, base_depth=2, mass_budget=0)),
                (root, 'rect4', dict(passes=0, base_depth=4, mass_budget=1e-4)),
                (root, 'grow246', dict(base_depth=2, max_depth=6, selection_updates=8, added_edges=8000)),
                (root, 'grow46', dict(base_depth=4, max_depth=6, selection_updates=8, added_edges=8000))]
    elif a.mode == 'selection':
        for root in (0, 2, 5):
            for selector, share in (('reach', 0.), ('mixed', .25)):
                for n in (4, 8, 16, 32, 64):
                    jobs.append((root, f'{selector}_{n}', dict(selection_updates=n, deviation_share=share, added_edges=16000)))
    elif a.mode == 'compression':
        for root in (0, 2, 5, 6):
            for delta in (0., .0001, .001, .005):
                jobs.append((root, f'mass_{delta:g}', dict(passes=0, base_depth=4, mass_budget=delta)))
    elif a.mode == 'depth':
        for root in (0, 2, 5, 6):
            for base, maximum, edges in ((2, 2, 0), (4, 4, 0), (2, 6, 16000), (4, 6, 16000), (4, 6, 64000)):
                for selector, share in (('reach', 0.), ('mixed', .25)) if edges else [('reach', 0.)]:
                    jobs.append((root, f'd{base}_{maximum}_{edges}_{selector}', dict(base_depth=base,
                        max_depth=maximum, passes=3 if edges else 0, added_edges=edges,
                        selection_updates=a.selection_updates, deviation_share=share)))
    elif a.mode == 'batch':
        for root in (0, 5):
            for batch in (1, 2, 4, 8, 16):
                jobs.append((root, f'batch_{batch}', dict(base_depth=2, passes=0, batch=batch)))
    elif a.mode == 'batch-high':
        for root in (0, 5):
            for batch in (32, 64, 128):
                jobs.append((root, f'batch_{batch}', dict(base_depth=2, passes=0, batch=batch)))
    elif a.mode == 'leaf':
        for root in (0, 5):
            for band in (1, 2, 4, 8, 16):
                for depth in (2, 4):
                    jobs.append((root, f'band{band}_depth{depth}', dict(base_depth=depth, passes=0, leaf_band=band)))
    rows = []
    for index, (root, name, config) in enumerate(jobs):
        key = f'{a.mode}_r{root}_{name}_u{a.updates}_b{a.leaf_band}'
        dest = OUT/'cases'/f'{key}.json'
        if dest.exists(): rows.append(json.loads(dest.read_text())); continue
        if (OUT/'PAUSE').exists(): event(kind='paused', mode=a.mode); return
        saved = load_position(root, d, t, c)
        pos = saved['position']; x, y = (pos[k].to(d.device) for k in ('x', 'y')); last = pos['last']
        config = dict(config); batch = config.pop('batch', 1)
        config.setdefault('leaf_band', a.leaf_band)
        x, y = x.expand(batch, -1).contiguous(), y.expand(batch, -1).contiguous()
        event(kind='case_start', mode=a.mode, root=root, last=last, method=name, completed=index, total=len(jobs))
        start = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        if name == 'legacy2':
            net = HalfCallValue(d, t, c).eval(); net.zero_residual = True
            tree = SelectiveFrontierTree(d, t, last, 0)
            engine = SeatHalfEngine(tree, net, 1, graph=True, stable_numerics=True)
            output = engine.run(x, y, a.updates, values=False)
            p = tree.normalize_strategy(engine.sums[0]); degree = int(tree.degrees[0])
            root_policy = p[0, :degree].T.cpu()
            synchronize(d.device)
            metrics = dict(total_seconds=time.perf_counter()-start, edges=tree.e, depth=2,
                hands=[len(d), len(d)], discarded_mass=[0.], boundary_depths=[2])
            began = time.perf_counter(); engine.run(x, y, a.updates, values=False); synchronize(d.device)
            metrics['reused_solve_seconds'] = time.perf_counter()-began
            del p, output, engine, net, tree
        else:
            output = grow_search(d, t, x, y, last, 0, updates=a.updates, **config,
                log=lambda **kw: event(mode=a.mode, root=root, method=name, completed=index, total=len(jobs), **kw))
            engine = output['engine']; tree = engine.tree
            rows_adapter = FullHandRows(tree, output['average'], output['mapping'], d, t, x, y)
            root_policy = rows_adapter.rows(torch.arange(int(tree.degrees[0]), device=d.device))[0].T.cpu()
            metrics = output['metrics']
            metrics['extensions'] = [str(m) for m in tree.extensions]
            # A second identical-shape solve measures graph/buffer reuse separately.
            if a.mode in ('smoke', 'batch', 'batch-high', 'leaf'):
                cx, cy = engine.x.clone(), engine.y.clone(); began = time.perf_counter()
                engine.run(cx, cy, a.updates); synchronize(d.device)
                metrics['reused_solve_seconds'] = time.perf_counter()-began
            del rows_adapter, engine, tree, output
        reference = saved['solved']['full']['root_policy']
        marginal = (x[:1]*(y[:1]@d.T)); marginal /= marginal.sum()
        metrics['root_tv_to_saved_full4'] = float((.5*(root_policy-reference).abs().sum(1)*marginal[0].cpu()).sum())
        metrics['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        row = dict(key=key, mode=a.mode, root=root, last=last, method=name, updates=a.updates,
            config=config, batch=batch, **metrics)
        atomic_json(dest, row); torch.save(dict(root_policy=root_policy, position=pos), dest.with_suffix('.pt'))
        rows.append(row); snapshot_results(); event(kind='case_complete', **row)
        gc.collect()  # Outside search; no allocator clear between growth stages.
    text = '| Root / claim | Method | Hands | Total s | Reused s | Root TV to saved full4 | Peak GiB |\n|---|---|---|---|---|---|---|\n'
    for row in rows:
        text += f"| {row['root']} / {row['last']+1} | {row['method']} | {row['hands']} | {row['total_seconds']:.2f} | {row.get('reused_solve_seconds',float('nan')):.2f} | {100*row['root_tv_to_saved_full4']:.3f}% | {row['peak_allocated_gib']:.2f} |\n"
    report(f"Completed {a.mode} screen, {a.updates} final updates. Reference root-policy distance is diagnostic, not playing strength.\n\n"+text)
    event(kind='complete', mode=a.mode, completed=len(rows), total=len(jobs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['smoke','selection','compression','depth','batch','batch-high','leaf'], default='smoke')
    p.add_argument('--updates', type=int, default=128); p.add_argument('--selection-updates', type=int, default=16)
    p.add_argument('--leaf-band', type=int, default=0)
    p.add_argument('--launch', action='store_true'); a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.launch:
        with (OUT/f'{a.mode}_worker.log').open('a') as f:
            child = subprocess.Popen([sys.executable, '-u', __file__, *[z for z in sys.argv[1:] if z != '--launch']],
                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(OUT/'worker_pid.json', dict(pid=child.pid, mode=a.mode)); print(json.dumps(dict(pid=child.pid)))
    else:
        try: run(a)
        except Exception:
            event(kind='failed', mode=a.mode, error=traceback.format_exc()); raise
