"""Finite, isolated plateau diagnostics. Never resumes or edits a learner recipe."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def pause(a):
    source = Path(a.source).resolve()
    checkpoint = source / 'checkpoint.pt'
    assert checkpoint.stat().st_size > 1_000_000
    summary = json.loads((source / 'summary.json').read_text())
    status = json.loads((source / 'status.json').read_text())
    (source / 'PAUSE').touch()
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = path.read_bytes().decode().split('\0')
        except (OSError, UnicodeError):
            continue
        if not any(Path(arg).name == 'run_pbs_depth_learning.py' for arg in argv[1:]):
            continue
        if '--out' not in argv:
            continue
        if Path(argv[argv.index('--out') + 1]).resolve() == source:
            found.append(int(path.parent.name))
    assert len(found) <= 1, found
    receipt = dict(source=str(source), checkpoint_bytes=checkpoint.stat().st_size,
                   saved_round=summary['active']['round'], interrupted_status=status,
                   terminated_pids=found, time=time.time(), automatic_resume=False)
    write_json(Path(a.out) / 'pause_receipt.json', receipt)
    for pid in found:
        os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if all(not Path(f'/proc/{pid}').exists() for pid in found):
            break
        time.sleep(.2)
    assert all(not Path(f'/proc/{pid}').exists() for pid in found), found
    write_json(source / 'status.json', dict(kind='paused_for_plateau_diagnostics',
               round=receipt['saved_round'], diagnostics=str(a.out),
               note='Completed checkpoint retained; unsaved collection interrupted.',
               utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print(json.dumps(receipt), flush=True)


def region(last):
    return 'opening' if last < 0 else 'early' if last < 23 else 'middle' if last < 48 else 'late3' if last < 60 else 'late4'


def audit(a):
    import fcntl
    import torch
    from scripts.pbs55_query_learning import Replay, subset
    from scripts.pbs55_runtime import game55
    from scripts.pbs_representation import make_model
    from scripts.pbs55_weighted_learning import hand_weights
    source, out = Path(a.source), Path(a.out)
    assert (source / 'PAUSE').exists()
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.manual_seed(8111453)
    torch.set_float32_matmul_precision('high')
    begin = time.perf_counter()
    state = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    replay = Replay(capacity=state['replay']['capacity'], recent=state['replay']['recent'])
    replay.load_state_dict(state['replay'])
    data = replay.data
    r = state['active']['round']
    weights = replay.weights(r)
    train = ~data['validation']
    tw = weights * train; tw /= tw.sum()
    vw = weights * ~train; vw /= vw.sum()
    regions = [region(v) for v in data['last'].tolist()]
    masks = {'all': torch.ones(len(weights), dtype=torch.bool), 'source/ordinary': data['source'] == 0,
             'source/query': data['source'] == 1, 'actor/0': data['actor'] == 0, 'actor/1': data['actor'] == 1}
    for name in ('opening', 'early', 'middle', 'late3', 'late4'):
        masks['region/' + name] = torch.tensor([v == name for v in regions])
    age = r - data['birth']
    for name, mask in [('fresh', age == 0), ('1to3', (age >= 1) & (age <= 3)),
                       ('4to8', (age >= 4) & (age <= 8)), ('9plus', age >= 9)]:
        masks['age/' + name] = mask
    for source_id, name in ((0, 'ordinary'), (1, 'query')):
        for zone in ('opening', 'early', 'middle', 'late3', 'late4'):
            masks[f'{name}/{zone}'] = (data['source'] == source_id) & masks['region/' + zone]
    d, t, c = game55('cuda')
    net = make_model(d, t, c, state['model_config']).eval()
    net.load_state_dict(state['model'], strict=False)
    errors = torch.empty((len(weights), 2))
    posterior_errors = torch.empty_like(errors)
    cf_errors = torch.empty_like(errors)
    support = torch.empty_like(errors)
    with torch.no_grad():
        for start in range(0, len(weights), 1024):
            sl = slice(start, start + 1024)
            x, y = data['x'][sl].cuda(), data['y'][sl].cuda()
            last, actor = data['last'][sl].cuda(), data['actor'][sl].cuda()
            pred = net.nonterminal(last, x, y, actor)
            w = hand_weights(d, x, y)
            post = hand_weights(d, x, y, floor=0)
            cf = hand_weights(d, x, y, floor=1)
            for s in (0, 1):
                e = (pred[s] - data[f'v{s}'][sl].cuda()).square()
                errors[sl, s] = (e * w[s]).sum(1).cpu()
                posterior_errors[sl, s] = (e * post[s]).sum(1).cpu()
                cf_errors[sl, s] = (e * cf[s]).sum(1).cpu()
                support[sl, s] = (1 / post[s].square().sum(1).clamp_min(1e-30)).cpu()
    summary = {}
    for name, mask in masks.items():
        if not bool(mask.any()):
            continue
        rec = dict(rows=int(mask.sum()), train_mass=float(tw[mask].sum()), validation_mass=float(vw[mask].sum()),
                   posterior_support=support[mask].mean(0).tolist())
        for split, all_w in [('train', tw), ('validation', vw)]:
            w = all_w[mask]
            if float(w.sum()) <= 0:
                continue
            w = w / w.sum()
            rec[split + '_ess'] = float(1 / w.square().sum())
            for label, e in [('rmse', errors), ('posterior_rmse', posterior_errors), ('cf_rmse', cf_errors)]:
                rec[split + '_' + label] = ((e[mask] * w[:, None]).sum(0).sqrt()).tolist()
        summary[name] = rec
    # Preserve the existing source-stratified holdout. Use several public keys
    # per region to allow efficient batches without selecting only cheap roots.
    gen = torch.Generator().manual_seed(8111453)
    selected, groups = [], []
    for zone in ('early', 'middle', 'late3', 'late4'):
        eligible = data['validation'] & masks['region/' + zone] & (data['last'] < 68)
        keys = sorted(set(zip(data['last'][eligible].tolist(), data['actor'][eligible].tolist())))
        keys = [key for key in keys if int((eligible & (data['last'] == key[0]) & (data['actor'] == key[1])).sum()) >= 8]
        if not keys:
            continue
        choices = sorted(set([0, len(keys)//2]))
        for key_index in choices:
            last, actor = keys[key_index]
            eligible_key = eligible & (data['last'] == last) & (data['actor'] == actor)
            ids = []
            for src in (0, 1):
                pool = (eligible_key & (data['source'] == src)).nonzero().flatten()
                ids.extend(pool[torch.randperm(len(pool), generator=gen)[:8]].tolist())
            if len(ids) < 16:
                pool = eligible_key.nonzero().flatten()
                more = [int(v) for v in pool[torch.randperm(len(pool), generator=gen)] if int(v) not in ids]
                ids.extend(more[:16-len(ids)])
            rows = list(range(len(selected), len(selected) + len(ids)))
            groups.append(dict(last=last, actor=actor, region=zone, rows=rows))
            selected.extend(ids)
    ix = torch.tensor(selected)
    package = dict(model=state['model'], model_config=state['model_config'], round=r,
                   config=state['config'], data=subset(data, ix), source_indices=ix,
                   groups=groups, source=str(source))
    torch.save(package, out / 'panel.pt')
    torch.save(dict(model=state['model'], model_config=state['model_config'], round=r,
                    config=state['config']), out / 'frozen_model.pt')
    # Recover fresh/refresh claim allocation from event deltas, not guessed lineage.
    allocation = {}; previous = {}; collecting = None
    with (source / 'events.jsonl').open() as f:
        for line in f:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('kind') == 'collection_start':
                collecting = event['collecting_round']
            if event.get('kind') != 'query_label_progress' or collecting is None or collecting > r:
                continue
            key = (collecting, round(event['budget_seconds'], 3))
            completed = event['completed']; old = previous.get(key, 0)
            if completed < old:
                old = 0
            added = completed - old; previous[key] = completed
            if added < 0:
                continue
            rec = allocation.setdefault(str(collecting), {})
            budget_key = str(key[1]); chunk = rec.setdefault(budget_key, dict(rows=0, by_region={}, by_last={}))
            chunk['rows'] += added
            zone = region(event['last']); last = str(event['last'])
            chunk['by_region'][zone] = chunk['by_region'].get(zone, 0) + added
            chunk['by_last'][last] = chunk['by_last'].get(last, 0) + added
    report = dict(round=r, source=str(source), rows=len(weights), groups=summary,
                  query_allocations=allocation, panel_groups=groups, panel_rows=len(ix),
                  seconds=time.perf_counter()-begin,
                  caveat='Saved replay lacks query-kind, parent lineage and pre-refresh birth; inference is limited to retained metadata.')
    write_json(out / 'audit.json', report)
    print(json.dumps(dict(round=r, rows=len(weights), seconds=report['seconds'], groups=summary,
                          panel_groups=groups)), flush=True)


def solver(a):
    import fcntl
    import torch
    from scripts.pbs55_runtime import game55, Opponent55
    from scripts.pbs_representation import make_model
    from scripts.pbs55_weighted_learning import hand_weights
    from scripts.pbs_target_budget_diagnostic import solve_summary, gate
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_representation_runtime import RepresentationEngine
    from scripts.pbs_broad_avg import BroadAvgEngine
    from scripts.pbs_selective_search import ForestTree, choose_extensions
    from scripts.pbs_strong_search import scheduled_updates
    out = Path(a.out)
    assert Path(a.source, 'PAUSE').exists()
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1); torch.manual_seed(8111453)
    torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True)
    package = torch.load(out / 'panel.pt', map_location='cpu', weights_only=False)
    data = package['data']; arm = package['config']['arm']
    d, t, c = game55('cuda')
    net = make_model(d, t, c, package['model_config'], package['model']).eval()
    started = time.perf_counter()
    def log(**kw):
        item = dict(**kw, seconds=time.perf_counter()-started,
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        write_json(out / 'solver_status.json', item)
        with (out / 'solver_events.jsonl').open('a') as f:
            f.write(json.dumps(item) + '\n')
        print(json.dumps(item), flush=True)
    log(kind='gate_start')
    evidence = gate(d, t, net, data)
    write_json(out / 'solver_gate.json', evidence)
    log(kind='gate_passed')
    proposal = Opponent55(path=package['config']['opponent']) if arm == 'B' else None
    results = []
    for gi, group in enumerate(package['groups']):
        if time.perf_counter()-started >= a.max_seconds:
            break
        eligible = torch.tensor(group['rows'])
        rows = []
        for source in (0, 1):
            rows.extend(eligible[data['source'][eligible] == source][:a.rows_per_group//2].tolist())
        rows.extend(v for v in eligible.tolist() if v not in rows)
        rows = rows[:a.rows_per_group]
        last, actor = group['last'], group['actor']
        x, y = data['x'][rows].cuda(), data['y'][rows].cuda()
        with torch.no_grad():
            prediction = torch.stack(net.nonterminal(data['last'][rows].cuda(), x, y, actor), 1).cpu()
            weights = torch.stack(hand_weights(d, x, y), 1).cpu()
            posterior = torch.stack(hand_weights(d, x, y, floor=0), 1).cpu()
            if arm == 'B':
                histories = [int(lo) | (int(hi) << 62) for lo, hi in zip(data['history_lo'][rows], data['history_hi'][rows])]
                selected, timing = choose_extensions(d, last, actor, x, y, histories, proposal, t.shape[-1])
                tree = ForestTree(d, t, last, actor, histories, selected)
                broad = True
            else:
                remain = 68-last
                depth = 2 if remain > 20 else 3 if remain > 8 else min(4, remain)
                tree = SharedMassTree(d, t, last, actor, depth=depth, shared_calls=True)
                broad = depth > 2
            outputs = {}; timings = {}
            settings = [(4, scheduled_updates(last)), (4, 4096), (1, 4096), (1, 8192)]
            settings = list(dict.fromkeys(settings))
            if last < 23:
                settings.insert(0, (4, 1024))
            for refresh, updates in settings:
                if time.perf_counter()-started >= a.max_seconds and len(outputs) >= 2:
                    break
                tag = f'r{refresh}_u{updates}'
                tick = time.perf_counter()
                log(kind='solve_start', group=gi, last=last, actor=actor, rows=len(rows),
                    refresh=refresh, updates=updates, nodes=tree.n)
                engine = (BroadAvgEngine(tree, net, 1 if arm == 'B' else len(rows),
                          refresh=refresh, graph=True, chunk=16384) if broad else
                          RepresentationEngine(tree, net, len(rows), graph=True, refresh=refresh))
                if arm != 'B':
                    answer = solve_summary(engine, x, y, updates, broad)
                else:
                    got = engine.run(x[None], y[None], updates, values=True,
                                     draws=torch.full((1, len(rows)), updates, device=x.device, dtype=torch.long))
                    average = tree.normalize_strategy(engine.sums[0])
                    reach = tree.reaches(average, x[None], y[None])
                    engine.correcting = False; engine.fresh = True; engine.phase = 0
                    leaves = tree.leaves(reach, engine) if len(tree.boundary) else None
                    _, q = engine.backup_seat(average, reach, actor, None if leaves is None else leaves[actor])
                    edges = tree.levels[0]['edges']
                    p = average[:, edges].reshape(len(rows), -1, len(d))
                    mass = y @ d.T if actor == 0 else x @ d
                    root_q = q[:, edges].reshape_as(p) / mass[:, None].clamp_min(1e-30)
                    answer = dict(values=torch.stack([v[0] for v in got['values']], 1).cpu(),
                                  policy=p.cpu(), q=root_q.cpu(), actions=tree.column[edges].reshape(len(rows), -1)[0].cpu())
                    torch.testing.assert_close(p.sum(1), torch.ones_like(x), atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close((p*root_q).sum(1), got['values'][actor][0], atol=2e-5, rtol=2e-4)
                    del got, average, reach, leaves, q, p, root_q
                torch.cuda.synchronize()
                timings[tag] = time.perf_counter()-tick
                outputs[tag] = answer
                torch.save(dict(group=group, rows=rows, answer=answer, refresh=refresh,
                                updates=updates, seconds=timings[tag]), out / f'solver_g{gi:02d}_{tag}.pt')
                log(kind='solve_complete', group=gi, last=last, tag=tag, duration=timings[tag])
                del engine; gc.collect(); torch.cuda.empty_cache()
            reference = outputs.get('r1_u8192', outputs.get('r1_u4096', list(outputs.values())[-1]))
            old = torch.stack((data['v0'][rows], data['v1'][rows]), 1)
            def error(v, target):
                return ((v-target).square()*weights).sum((1, 2)).div(2).sqrt().tolist()
            comparisons = {}
            for tag, value in outputs.items():
                delta = value['policy']-reference['policy']
                comparisons[tag] = dict(prediction_rmse=error(prediction, value['values']),
                    old_label_rmse=error(old, value['values']), reference_rmse=error(value['values'], reference['values']),
                    root_tv=(delta.abs().sum(1)*posterior[:, actor]).sum(1).div(2).tolist(),
                    common_q_delta=((delta*reference['q']).sum(1)*posterior[:, actor]).sum(1).tolist())
            record = dict(group=group, rows=rows, source=data['source'][rows].tolist(),
                          label_age=(package['round']-data['birth'][rows]).tolist(),
                          prediction_old_rmse=error(prediction, old), comparisons=comparisons, timings=timings)
            results.append(record)
            write_json(out / 'solver_results.json', dict(round=package['round'], arm=arm,
                       groups=results, seconds=time.perf_counter()-started, complete=False))
            del tree, outputs; gc.collect(); torch.cuda.empty_cache()
    write_json(out / 'solver_results.json', dict(round=package['round'], arm=arm,
               groups=results, seconds=time.perf_counter()-started, complete=len(results)==len(package['groups'])))
    log(kind='finished', groups=len(results))


def fit(a):
    import copy
    import fcntl
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs_representation import make_model, compact_state
    from scripts.pbs55_query_learning import Replay, FIELDS
    from scripts.pbs55_weighted_learning import fit_weighted, hand_weights
    out, source = Path(a.out), Path(a.source)
    assert (source / 'PAUSE').exists()
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1); torch.set_float32_matmul_precision('high')
    state = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    replay = Replay(capacity=state['replay']['capacity'], recent=state['replay']['recent'])
    replay.load_state_dict(state['replay']); data = replay.data
    round_number = state['active']['round']; original = replay.weights(round_number)
    panel = torch.load(out / 'panel.pt', map_location='cpu', weights_only=False)
    solved = json.loads((out / 'solver_results.json').read_text())
    assert len(solved['groups']) >= 4, 'Need at least four fully saved public-key groups'
    d, t, c = game55('cuda')
    started = time.perf_counter()
    def log(**kw):
        item = dict(**kw, elapsed=time.perf_counter()-started)
        write_json(out / 'fit_status.json', item)
        with (out / 'fit_events.jsonl').open('a') as f:
            f.write(json.dumps(item) + '\n')
        print(json.dumps(item), flush=True)
    @torch.no_grad()
    def assess(net):
        result = []
        for gi, group in enumerate(solved['groups']):
            ids = group['rows']; pd = panel['data']
            x, y = pd['x'][ids].cuda(), pd['y'][ids].cuda()
            pred = torch.stack(net.nonterminal(pd['last'][ids].cuda(), x, y, pd['actor'][ids].cuda()), 1).cpu()
            weights = torch.stack(hand_weights(d, x, y), 1).cpu()
            targets = {'saved': torch.stack((pd['v0'][ids], pd['v1'][ids]), 1)}
            for tag in group['comparisons']:
                record = torch.load(out / f'solver_g{gi:02d}_{tag}.pt', map_location='cpu', weights_only=False)
                targets[tag] = record['answer']['values']
            errors = {tag: ((pred-value).square()*weights).sum(2).tolist() for tag, value in targets.items()}
            call = torch.stack(net.call_values(pd['last'][ids].cuda(), x, y, pd['actor'][ids].cuda()), 1).cpu()
            actor = int(pd['actor'][ids[0]])
            bounds = {}
            for tag, value in {'prediction': pred, **targets}.items():
                deficit = (call[:, actor]-value[:, actor]).clamp_min(0)
                bounds[tag] = dict(mean_deficit=(deficit*weights[:, actor]).sum(1).tolist(),
                    mass_below_call_001=((deficit>.01)*weights[:, actor]).sum(1).tolist())
            result.append(dict(last=group['group']['last'], region=group['group']['region'], rows=ids,
                               source=group['source'], label_age=group['label_age'], seat_mse=errors, call_bounds=bounds))
        return result
    prefix = 'symmetry' if a.action == 'symmetry' else 'fit'
    variants = ([('symmetry25', 'huber'), ('symmetry50', 'huber')] if prefix == 'symmetry' else
                [('control_huber', 'huber'), ('mse', 'mse'), ('early_balance', 'huber'), ('recent_labels', 'huber')])
    records = {}
    net = make_model(d, t, c, state['model_config'], state['model']).eval()
    records['unchanged'] = dict(panel=assess(net))
    del net
    write_json(out / f'{prefix}_results.json', dict(round=round_number, variants=records, complete=False))
    for name, loss in variants:
        torch.manual_seed(8111471)
        net = make_model(d, t, c, state['model_config'], state['model']).eval()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
        optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
        weights = original.clone(); train = ~data['validation']
        if name == 'early_balance':
            weights[train] = 0
            for mask, share in [((data['last'] >= 0) & (data['last'] < 23), .30),
                                ((data['last'] >= 23) & (data['last'] < 48), .40),
                                (data['last'] >= 48, .30)]:
                ix = mask & train
                weights[ix] = share * original[ix] / original[ix].sum()
        if name == 'recent_labels':
            age = round_number-data['birth']
            weights[train] = 0
            for mask, share in [(age == 0, .50), ((age > 0) & (age <= 3), .50)]:
                ix = mask & train
                weights[ix] = share * original[ix] / original[ix].sum()
        # Identical ORIGINAL validation selection weights for every fitting arm.
        weights[data['validation']] = original[data['validation']]
        fit_data = {k:data[k] for k in FIELDS}
        validation = data['validation']; fresh_mask = data['birth']==round_number
        if name.startswith('symmetry'):
            share = .25 if name=='symmetry25' else .50
            swap = dict(last=data['last'], actor=1-data['actor'], x=data['y'], y=data['x'],
                        v0=data['v1'], v1=data['v0'], count=data['count'])
            fit_data = {k:torch.cat((data[k],swap[k])) for k in FIELDS}
            first, second = original*(1-share), original*share
            # Original validation set/selection metric; neither orientation
            # of an original validation row is permitted in training.
            first[data['validation']] = original[data['validation']]
            second[data['validation']] = 0
            weights = torch.cat((first,second))
            validation = validation.repeat(2); fresh_mask=fresh_mask.repeat(2)
        log(kind='fit_variant_start', variant=name)
        def fitlog(**kw):
            if kw['kind'] != 'fit_progress' or kw['step'] % 500 == 0:
                log(variant=name, **kw)
        fitted = fit_weighted(net, optimizer, [fit_data], steps=4000,
                              lr=1e-4, loss_kind=loss, sampling_weights=weights,
                              validation_mask=validation, fresh_mask=fresh_mask,
                              diagnostics=True, log=fitlog)
        records[name] = dict(fit=fitted, panel=assess(net))
        torch.save(dict(model=compact_state(net), model_config=state['model_config'], variant=name,
                        parent_round=round_number), out / f'fit_{name}.pt')
        write_json(out / f'{prefix}_results.json', dict(round=round_number, variants=records, complete=False,
                   caveat='Warm fitting screen; original replay validation selects. Fresh-teacher panel never used in fitting or selection.'))
        log(kind='fit_variant_complete', variant=name, selected=fitted['selected_step'], rmse=fitted['rmse'])
        del net, optimizer; gc.collect(); torch.cuda.empty_cache()
    write_json(out / f'{prefix}_results.json', dict(round=round_number, variants=records, complete=True,
               seconds=time.perf_counter()-started,
               caveat='Warm fitting screen; original replay validation selects. Fresh-teacher panel never used in fitting or selection.'))
    log(kind='finished')


def stability(a):
    import fcntl
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs_representation import make_model
    from scripts.pbs55_weighted_learning import hand_weights
    from scripts.pbs_target_budget_diagnostic import solve_summary
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_representation_runtime import RepresentationEngine
    from scripts.pbs_broad_avg import BroadAvgEngine
    from scripts.pbs18_value_v2 import valid_range
    out = Path(a.out)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert Path(a.source, 'PAUSE').exists()
    torch.set_num_threads(1); torch.manual_seed(8111453)
    torch.use_deterministic_algorithms(True)
    package = torch.load(out / 'panel.pt', map_location='cpu', weights_only=False)
    data = package['data']
    solved = json.loads((out / 'solver_results.json').read_text())
    d, t, c = game55('cuda')
    net = make_model(d, t, c, package['model_config'], package['model']).eval()
    class StableBroad(BroadAvgEngine):
        def counterfactual(self, last, x, y, actor):
            values = self.leaf(x, y, self.phase, self.fresh)
            if not self.correcting:
                return values
            value = values[self.phase].reshape_as(self.previous[self.phase])
            old = self.previous[self.phase]
            effective = value + (self.counter / 2) * (value-old)
            old.copy_(value)
            result = list(values); result[self.phase] = effective.reshape_as(values[self.phase])
            return tuple(result)
    class StableCompact(RepresentationEngine):
        def leaf_values(self, ranges, need):
            if not self.correcting:
                return self.direct_values(ranges, need)
            p0, p1 = self.averages[self.phase]
            x, y = (self.x, self.y) if self.a == 0 else (self.y, self.x)
            xx = (x[:, None]*p0[:, 1:])[:, self.ni].reshape(-1, self.h)
            yy = (y[:, None]*p1[:, self.ni, self.nj]).reshape(-1, self.h)
            raw = (xx, yy) if self.a == 0 else (yy, xx)
            value = self.direct_values(raw, self.phase)
            result = tuple(v+(self.counter/2)*(v-old) for v, old in zip(value, self.previous[self.phase]))
            for old, v in zip(self.previous[self.phase], value):
                old.copy_(v)
            return result
    prefix = 'verify' if a.action == 'verify' else 'stability'
    started = time.perf_counter(); records = []
    def log(**kw):
        item = dict(**kw, seconds=time.perf_counter()-started)
        write_json(out / f'{prefix}_status.json', item)
        with (out / f'{prefix}_events.jsonl').open('a') as f:
            f.write(json.dumps(item)+'\n')
        print(json.dumps(item), flush=True)
    with torch.no_grad():
        for gi in (range(len(solved['groups'])) if prefix=='verify' else (2, 5)):
            group = solved['groups'][gi]; last=group['group']['last']; actor=group['group']['actor']
            rows = group['rows']
            if prefix=='verify':
                rows = [i for i in package['groups'][gi]['rows'] if i not in rows][:4]
            x, y = data['x'][rows].cuda(), data['y'][rows].cuda()
            remain=68-last
            depth = 2 if remain>20 else 3 if remain>8 else min(4,remain)
            tree = SharedMassTree(d, t, last, actor, depth=depth, shared_calls=True)
            weights = torch.stack(hand_weights(d, x, y), 1).cpu()
            post = torch.stack(hand_weights(d, x, y, floor=0), 1).cpu()
            values = {}; timings = {}
            settings = [('high', False), ('highest', True)] if prefix=='verify' else [('high', False), ('high', True), ('highest', False), ('highest', True)]
            updates = (4096 if last<23 else 2048 if last<48 else 8192 if gi==5 else 512) if prefix=='verify' else 8192
            refresh = 4 if prefix=='verify' and gi!=5 else 1
            calls = torch.stack(net.call_values(data['last'][rows].cuda(),x,y,actor),1).cpu()
            bounds = {}
            for precision, stable in settings:
                tag=precision+('_stable' if stable else '_original')
                torch.set_float32_matmul_precision(precision)
                cls = (StableBroad if stable else BroadAvgEngine) if depth > 2 else (StableCompact if stable else RepresentationEngine)
                tick = time.perf_counter()
                engine = cls(tree, net, len(rows), refresh=refresh, graph=True)
                log(kind='start', tag=tag, last=last)
                values[tag] = solve_summary(engine, x, y, updates, depth > 2)
                deficit=(calls[:,actor]-values[tag]['values'][:,actor]).clamp_min(0)
                bounds[tag]=(deficit*weights[:,actor]).sum(1).tolist()
                torch.cuda.synchronize(); timings[tag]=time.perf_counter()-tick
                torch.save(values[tag], out/f'{prefix}_g{gi}_{tag}.pt')
                log(kind='complete', tag=tag, last=last, duration=timings[tag])
                del engine; gc.collect(); torch.cuda.empty_cache()
            ref = values['highest_stable']
            comparison = {}
            for tag, v in values.items():
                comparison[tag] = dict(value_rmse=(((v['values']-ref['values']).square()*weights).sum((1,2))/2).sqrt().tolist(),
                    policy_tv=((v['policy']-ref['policy']).abs().sum(1)*post[:,actor]).sum(1).div(2).tolist(),
                    common_q_delta=(((v['policy']-ref['policy'])*ref['q']).sum(1)*post[:,actor]).sum(1).tolist())
            records.append(dict(last=last, actor=actor, rows=rows, timings=timings, comparison=comparison,
                                updates=updates,refresh=refresh,mean_call_deficits=bounds))
            write_json(out/f'{prefix}_results.json',dict(groups=records,seconds=time.perf_counter()-started,complete=False))
        write_json(out/f'{prefix}_results.json',dict(groups=records,seconds=time.perf_counter()-started,complete=True))
        log(kind='finished')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['pause', 'audit', 'solver', 'fit', 'symmetry', 'stability', 'verify', 'launch'])
    p.add_argument('--source', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--rows-per-group', type=int, default=4)
    p.add_argument('--max-seconds', type=float, default=1500)
    p.add_argument('--task', default='solver')
    a = p.parse_args()
    if a.action == 'launch':
        assert a.task in ('solver', 'fit', 'symmetry', 'stability', 'verify')
        command = [sys.executable, '-u', str(Path(__file__).resolve()), a.task,
                   '--source', a.source, '--out', a.out, '--max-seconds', str(a.max_seconds),
                   '--rows-per-group', str(a.rows_per_group)]
        session = 'pbs_plateau_' + a.task + '_' + Path(a.out).name
        assert subprocess.run(['tmux', 'has-session', '-t', '=' + session], capture_output=True).returncode != 0
        shell = shlex.join(command) + ' >> ' + shlex.quote(str(Path(a.out) / (a.task + '.log'))) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(Path.cwd()), shell], check=True)
        print(json.dumps(dict(session=session, command=command)), flush=True)
        return
    {'pause': pause, 'audit': audit, 'solver': solver, 'fit': fit, 'symmetry': fit, 'stability': stability, 'verify': stability}[a.action](a)


if __name__ == '__main__':
    main()
