"""Finite target-budget diagnostic on one frozen network and saved held-out PBSs.

Independent budget solves deliberately reuse graph allocations, not live regrets:
extracting production targets can overwrite the current policy and leaf cache.
No fitting, matches, opening solve, or automatic training resume is performed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

BUDGETS = (512, 1024, 2048, 4096)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def region(last):
    return 'early' if last < 23 else 'middle' if last < 48 else 'depth3' if last < 60 else 'depth4'


def depth(last, claims=69):
    n = claims-last-1
    return 2 if n > 20 else 3 if n > 8 else min(4, n)


def select_panel(data, total=256, seed=8111257):
    """Balanced diagnostic strata, not an estimate of whole-game visitation."""
    generator = torch.Generator().manual_seed(seed)
    eligible = data['validation'].bool() & (data['last'] >= 0) & (data['last'] < 68)
    strata = {}
    for last, actor in sorted(set(zip(data['last'][eligible].tolist(), data['actor'][eligible].tolist()))):
        ids = (eligible & (data['last'] == last) & (data['actor'] == actor)).nonzero().flatten()
        if len(ids) >= 4:
            strata.setdefault((region(last), actor), []).append((last, actor, ids))
    if not strata:
        raise RuntimeError('No held-out nonterminal PBS groups')
    # Three different public keys per supported region/actor keep GPU batches
    # useful while covering more than one exact claim. No synthetic actor swaps.
    groups = []
    for key in sorted(strata):
        candidates = strata[key]
        choice = torch.randperm(len(candidates), generator=generator)[:3].tolist()
        for j in choice:
            last, actor, ids = candidates[j]
            ids = ids[torch.randperm(len(ids), generator=generator)]
            groups.append(dict(last=last, actor=actor, region=key[0], ids=ids))
    chosen = [[] for _ in groups]
    while sum(map(len, chosen)) < total:
        advanced = False
        for i, g in enumerate(groups):
            if len(chosen[i]) < len(g['ids']) and sum(map(len, chosen)) < total:
                chosen[i].append(int(g['ids'][len(chosen[i])]))
                advanced = True
        if not advanced:
            raise RuntimeError('Too few unique held-out positions in selected keys')
    indices = []; result = []; loads = [0., 0.]
    for i, g in enumerate(groups):
        n = len(chosen[i]); start = len(indices); indices.extend(chosen[i])
        dep = depth(g['last']); remain = 68-g['last']
        cap = 8 if g['last'] < 23 else 16 if dep == 2 else 256
        cost = math.ceil(n/cap) * sum(math.comb(remain, j) for j in range(dep+1))
        result.append(dict(group=i, last=g['last'], actor=g['actor'], region=g['region'],
                           depth=dep, rows=list(range(start, start+n)), estimated_work=cost))
    for g in sorted(result, key=lambda x: -x['estimated_work']):
        shard = min(range(2), key=lambda s: loads[s]); g['shard'] = shard
        loads[shard] += g['estimated_work']
    return torch.tensor(indices), result


def export(a):
    source = Path(a.source); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    target = out/'input.pt'
    if target.exists():
        print((out/'input_manifest.json').read_text()); return
    # A checkpoint is atomically replaced by the learner. CPU load captures one
    # complete published state without pausing an in-flight CUDA operation.
    state = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    assert state['config']['arm'] == 'A'
    data = state['replay']['data']; ix, groups = select_panel(data, a.rows, a.seed)
    panel = {k: v[ix].clone() for k, v in data.items()}
    package = dict(model=state['model'], model_config=state['model_config'],
                   round=state['active']['round'], data=panel, source_indices=ix, groups=groups,
                   source=str(source), seed=a.seed, budgets=BUDGETS)
    torch.save(package, target)
    manifest = dict(source=str(source), round=package['round'], rows=len(ix), seed=a.seed,
                    input_sha256=digest(target), bytes=target.stat().st_size,
                    held_out_only=True, budgets=BUDGETS, groups=groups,
                    sampling='balanced supported region/actor public keys; unique held-out rows; no reach-frequency claim',
                    validation_rows_available=int(data['validation'].sum()),
                    sources={str(k): int((panel['source'] == k).sum()) for k in panel['source'].unique().tolist()})
    write_json(out/'input_manifest.json', manifest); print(json.dumps(manifest), flush=True)


@torch.no_grad()
def solve_summary(engine, x, y, updates, broad):
    """Extract exactly the production final-average target and its root rows."""
    tree = engine.tree
    if broad:
        solved = engine.run(x, y, updates, values=True)
        average = tree.normalize_strategy(engine.sums[0])
        reaches = tree.reaches(average, x, y)
        engine.correcting = False; engine.fresh = True; engine.phase = 0
        leaves = tree.leaves(reaches, engine) if len(tree.boundary) else None
        _, q = engine.backup_seat(average, reaches, tree.actor,
                                 None if leaves is None else leaves[tree.actor])
        edges = tree.levels[0]['edges']
        mass = y @ tree.d.T if tree.actor == 0 else x @ tree.d
        root_q = q[:, edges] / mass[:, None].clamp_min(1e-30)
        root_policy = average[:, edges]
        engine.correcting = True
    else:
        solved = engine.run(x, y, updates)
        engine.correcting = False; engine.refresh_now = True
        q, _, _ = engine.backup()
        root_q = q[:, engine.root_cols] / engine.root_mass[tree.actor][:, None]
        root_policy = engine.averages[0][0][:, engine.root_cols]
        edges = engine.root_edges
    result = dict(values=torch.stack(solved['values'], 1).cpu(),
                  policy=root_policy.cpu(), q=root_q.cpu(), actions=tree.column[edges].cpu())
    assert bool(torch.isfinite(result['values']).all()) and bool(torch.isfinite(result['q']).all())
    assert float(result['values'].abs().max()) <= 1.001
    torch.testing.assert_close(result['policy'].sum(1), torch.ones_like(result['policy'][:, 0]), atol=2e-5, rtol=2e-5)
    return result


def metrics(outputs, prediction, weights, posterior, actor, ids):
    """Per-PBS metrics; statistical units are PBSs, never hand entries."""
    rows = []
    ref = outputs[max(outputs)]
    for i, rowid in enumerate(ids):
        w = weights[i]; own = posterior[i, actor]
        r = dict(row=int(rowid), budgets={}, differences={})
        for budget, out in outputs.items():
            values = out['values'][i]
            r['budgets'][str(budget)] = dict(
                prediction_mse=float(((prediction[i]-values).square()*w).sum()/2),
                p1_prediction_mse=float(((prediction[i, 0]-values[0]).square()*w[0]).sum()),
                p2_prediction_mse=float(((prediction[i, 1]-values[1]).square()*w[1]).sum()),
                call_probability=float((out['policy'][i, 0]*own).sum()),
                max_abs_target=float(values.abs().max()))
        for low, high in ((512, 1024), (1024, 2048), (2048, 4096), (512, 4096), (1024, 4096)):
            if low not in outputs or high not in outputs: continue
            l, h = outputs[low], outputs[high]
            delta = h['values'][i]-l['values'][i]
            policy_delta = h['policy'][i]-l['policy'][i]
            r['differences'][f'{low}-{high}'] = dict(
                target_mse=float((delta.square()*w).sum()/2),
                p1_target_mse=float((delta[0].square()*w[0]).sum()),
                p2_target_mse=float((delta[1].square()*w[1]).sum()),
                root_tv=float((policy_delta.abs().sum(0)*own).sum()/2),
                modal_action_disagreement=float(((l['policy'][i].argmax(0) != h['policy'][i].argmax(0))*own).sum()),
                # Same 4096 local continuation values for both root policies.
                # This is NOT whole-game regret or a safe-improvement certificate.
                common_q_policy_delta=float(((policy_delta*ref['q'][i]).sum(0)*own).sum()))
        rows.append(r)
    return rows


@torch.no_grad()
def gate(d, t, net, data):
    """Actual 5v5 same-budget eager/graph and independent backup checks."""
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_representation_runtime import RepresentationEngine
    from scripts.pbs_broad_avg import BroadAvgEngine
    evidence = []
    # Genuine saved beliefs; both actors and both engine types.
    x = data['x'][:2].to(d.device); y = data['y'][:2].to(d.device)
    for actor in (0, 1):
        for dep, last in ((2, 44), (3, 53), (4, 63)):
            tree = SharedMassTree(d, t, last, actor, depth=dep, shared_calls=True)
            def make(graph):
                return (BroadAvgEngine(tree, net, 2, refresh=4, graph=graph, chunk=16384)
                        if dep > 2 else RepresentationEngine(tree, net, 2, graph=graph, refresh=4))
            eager = make(False); expected = solve_summary(eager, x, y, 16, dep > 2)
            del eager; gc.collect()
            captured = make(True); actual = solve_summary(captured, x, y, 16, dep > 2)
            for key in ('values', 'policy', 'q'):
                torch.testing.assert_close(actual[key], expected[key], atol=5e-5, rtol=5e-4)
            # Re-running a different budget and returning to16 must reset all
            # mutable solver state, including final-target extraction changes.
            solve_summary(captured, x, y, 8, dep > 2)
            repeated = solve_summary(captured, x, y, 16, dep > 2)
            for key in ('values', 'policy', 'q'):
                torch.testing.assert_close(repeated[key], actual[key], atol=2e-6, rtol=2e-5)
            mass = y @ d.T if actor == 0 else x @ d
            projected = (actual['policy']*actual['q']).sum(1)
            supported = mass.cpu() > 1e-25
            torch.testing.assert_close(projected[supported], actual['values'][:, actor][supported], atol=2e-5, rtol=2e-4)
            evidence.append(dict(actor=actor, depth=dep, max_abs=float((actual['values']-expected['values']).abs().max())))
            del captured; gc.collect(); torch.cuda.empty_cache()
    return dict(passed=True, checks=evidence)


def run(a):
    import fcntl
    from scripts.pbs55_runtime import game55
    from scripts.pbs_representation import make_model
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_representation_runtime import RepresentationEngine
    from scripts.pbs_broad_avg import BroadAvgEngine
    from scripts.pbs55_weighted_learning import hand_weights
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    def log(**kw):
        record = {**kw, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        write_json(out/'status.json', record)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
    assert Path(a.paused_run, 'PAUSE').exists(), 'Expected explicit learner pause request'
    log(kind='waiting_for_training_checkpoint', shard=a.shard)
    with Path('artifacts/pbs_dual_gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            torch.set_num_threads(1); torch.manual_seed(8111257)
            torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('high')
            package = torch.load(a.input, map_location='cpu', weights_only=False)
            d, t, c = game55('cuda')
            net = make_model(d, t, c, package['model_config'], package['model']).eval()
            data = package['data']; start = time.perf_counter()
            write_json(out/'manifest.json', dict(input_sha256=digest(a.input), round=package['round'], shard=a.shard,
                       budgets=BUDGETS, refresh=4, script_sha256=digest(__file__),
                       source_sha256={p:digest('scripts/'+p+'.py') for p in
                         ('pbs_broad_avg','pbs_representation_runtime','pbs_seat_search','pbs55_weighted_learning')}))
            log(kind='gpu_parity_gate', shard=a.shard)
            write_json(out/'gate.json', gate(d, t, net, data))
            if a.gate_only: log(kind='gate_complete'); return
            groups = [g for g in package['groups'] if g['shard'] == a.shard]
            all_rows = []; times = []; completed = 0; total = sum(len(g['rows']) for g in groups)
            for g in groups:
                destination = out/f'group{g["group"]:02d}.json'
                if destination.exists():
                    saved = json.loads(destination.read_text()); all_rows.extend(saved['rows']); times.extend(saved['times'])
                    completed += len(g['rows']); continue
                last, actor, dep = g['last'], g['actor'], g['depth']
                ids = g['rows']; x = data['x'][ids].to(d.device); y = data['y'][ids].to(d.device)
                weights = torch.stack(hand_weights(d, x, y), 1).cpu()
                posterior = torch.stack(net.marginals(x, y), 1).cpu()
                prediction = torch.stack(net.nonterminal(data['last'][ids].to(d.device), x, y, actor), 1).cpu()
                tree = SharedMassTree(d, t, last, actor, depth=dep, shared_calls=True)
                cap = (8 if last < 23 else 16) if dep == 2 else len(ids)
                outputs = {}; group_times = []
                for begin in range(0, len(ids), cap):
                    xx, yy = x[begin:begin+cap], y[begin:begin+cap]
                    engine = (BroadAvgEngine(tree, net, len(xx), refresh=4, graph=True, chunk=16384)
                              if dep > 2 else RepresentationEngine(tree, net, len(xx), graph=True, refresh=4))
                    for budget in BUDGETS:
                        log(kind='solving', shard=a.shard, group=g['group'], last=last, actor=actor, depth=dep,
                            updates=budget, completed=completed+begin, total=total, batch=len(xx), seconds=time.perf_counter()-start)
                        tick = time.perf_counter(); result = solve_summary(engine, xx, yy, budget, dep > 2)
                        seconds = time.perf_counter()-tick
                        outputs.setdefault(budget, []).append(result)
                        group_times.append(dict(updates=budget, seconds=seconds, rows=len(xx), last=last, depth=dep))
                    del engine; gc.collect(); torch.cuda.empty_cache()
                combined = {b: {key: (parts[0][key] if key == 'actions' else torch.cat([p[key] for p in parts]))
                                 for key in parts[0]} for b, parts in outputs.items()}
                result_rows = metrics(combined, prediction, weights, posterior, actor, ids)
                for r in result_rows:
                    i = r['row']; r.update(last=last, actor=actor, depth=dep, region=g['region'],
                                          source=int(data['source'][i]), birth=int(data['birth'][i]))
                torch.save(dict(group=g, outputs=combined, prediction=prediction, weights=weights, posterior=posterior),
                           out/f'group{g["group"]:02d}.pt')
                write_json(destination, dict(group=g, rows=result_rows, times=group_times))
                all_rows.extend(result_rows); times.extend(group_times); completed += len(ids)
                write_json(out/'partial.json', dict(rows=all_rows, times=times, completed=completed, total=total))
                del outputs, combined, tree; gc.collect(); torch.cuda.empty_cache()
            report = dict(complete=True, rows=all_rows, times=times, seconds=time.perf_counter()-start,
                          shard=a.shard, round=package['round'], input_sha256=digest(a.input))
            write_json(out/'results.json', report); log(kind='complete', rows=len(all_rows), seconds=report['seconds'])
        except Exception:
            import traceback
            log(kind='failed', error=traceback.format_exc()); raise


def summarize(a):
    reports = [json.loads(Path(p).read_text()) for p in a.results]
    assert all(r['complete'] for r in reports)
    assert len({r['input_sha256'] for r in reports}) == 1
    rows = [r for report in reports for r in report['rows']]
    assert len({r['row'] for r in rows}) == len(rows)
    def aggregate(rs):
        out = dict(rows=len(rs), budgets={}, differences={})
        for b in BUDGETS:
            values = [r['budgets'][str(b)] for r in rs]
            out['budgets'][str(b)] = {k.replace('mse','rmse'): (sum(v[k] for v in values)/len(values))**.5
                                      for k in ('prediction_mse','p1_prediction_mse','p2_prediction_mse')}
            out['budgets'][str(b)]['call_probability'] = sum(v['call_probability'] for v in values)/len(values)
        for pair in rs[0]['differences']:
            values = [r['differences'][pair] for r in rs]
            out['differences'][pair] = {k.replace('mse','rmse'): (sum(v[k] for v in values)/len(values))**.5
                                       if k.endswith('mse') else sum(v[k] for v in values)/len(values) for k in values[0]}
        return out
    result = dict(round=reports[0]['round'], input_sha256=reports[0]['input_sha256'],
                  overall=aggregate(rows), strata={}, wall_seconds_by_shard=[r['seconds'] for r in reports])
    for field in ('region','actor','source','last'):
        result['strata'][field] = {str(v): aggregate([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}
    times = [t for report in reports for t in report['times']]
    result['timing'] = {str(b): dict(seconds=sum(t['seconds'] for t in times if t['updates'] == b),
                                   rows=sum(t['rows'] for t in times if t['updates'] == b)) for b in BUDGETS}
    write_json(a.out, result); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    ex = sub.add_parser('export'); ex.add_argument('--source', required=True); ex.add_argument('--out', required=True)
    ex.add_argument('--rows', type=int, default=256); ex.add_argument('--seed', type=int, default=8111257)
    ru = sub.add_parser('run'); ru.add_argument('--input', required=True); ru.add_argument('--out', required=True)
    ru.add_argument('--shard', type=int, choices=(0,1), required=True); ru.add_argument('--paused-run', required=True)
    ru.add_argument('--gate-only', action='store_true')
    su = sub.add_parser('summarize'); su.add_argument('--results', nargs='+', required=True); su.add_argument('--out', required=True)
    a = p.parse_args(); globals()[a.command](a)
