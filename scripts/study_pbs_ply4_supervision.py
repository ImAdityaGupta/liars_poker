"""Finite opening-frontier study. Does not mutate a production learner.

Collect genuine B12 opening queries, label a stratified subset, and compare
teacher budgets on held-out histories. Fitting is a separate resumable stage.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_selective_search import SelectiveSearch
from scripts.pbs_protected_supervision import ProtectedCapture, QueryTeacher, public_validation, histories, summary
from scripts.pbs55_query_learning import subset, concatenate
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json, save

SOURCE = Path('artifacts/pbs_strong_B_20261112')


def load_source():
    assert (SOURCE / 'PAUSE').exists(), 'Production learner must remain paused'
    return torch.load(SOURCE / 'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)


def zone(last):
    return 0 if last < 23 else 1 if last < 45 else 2 if last < 56 else 3


def select_queries(q, maximum=2048, seed=141819):
    """Round-robin distinct public histories within kind/claim-cost strata.

    Equal sample reserves per stratum prevent terminal labels exhausting the
    row limit. Compute caps remain explicit; exact counts are reported.
    """
    gen = torch.Generator().manual_seed(seed)
    chosen = []
    hs = histories(q)
    for z in range(4):
        for kind in (0, 1):
            ids = [i for i in torch.randperm(len(hs), generator=gen).tolist()
                   if zone(int(q['last'][i])) == z and int(q['query_kind'][i]) == kind]
            groups = {}
            for i in ids:
                groups.setdefault(hs[i], []).append(i)
            ordered = []
            for j in range(max(map(len, groups.values()), default=0)):
                ordered.extend(v[j] for v in groups.values() if j < len(v))
            chosen.extend(ordered[:maximum // 8])
    return subset(q, torch.tensor(chosen, dtype=torch.long))


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.manual_seed(141819)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    started = time.perf_counter()
    def log(**kw):
        event = dict(**kw, elapsed=time.perf_counter()-started,
                     utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        atomic_json(out/'status.json', event)
        with (out/'events.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
    state = load_source()
    d, t, c = game55('cuda')
    net = make_model(d, t, c, state['model_config'], state['model']).eval()
    assert state['active']['round'] == 12
    config = state['model_config']
    del state
    if (out/'captured.pt').exists():
        captured = torch.load(out/'captured.pt', map_location='cpu', weights_only=False)
        q = captured['queries']
        log(kind='capture_resume', rows=len(q['last']))
    else:
        cap = ProtectedCapture(d.device, 141820, capacity=32768, captures=128)
        cap.set_context([0], a.opening_updates)
        tree = SharedMassTree(d, t, -1, 0, depth=4, shared_calls=True)
        engine = BroadAvgEngine(tree, net, 1, refresh=4, graph=False, chunk=16384)
        root = d.new_full((1, len(d)), 1/len(d))
        log(kind='opening_start', updates=a.opening_updates)
        with torch.no_grad():
            engine.run(root, root, a.opening_updates, values=True,
                       observer=lambda *_: None, capture=cap, log=log)
        q = cap.finish()
        assert bool((q['query_ply'] == 4).all())
        save(out/'captured.pt', dict(queries=q, config=config, source_round=12,
                                    opening_updates=a.opening_updates))
        log(kind='capture_complete', summary=summary(q), seen=cap.seen)
        del engine, tree, cap
        gc.collect()
        torch.cuda.empty_cache()
    # Later iterates represent settled queries better. Retain early iterations
    # for training coverage, but report iteration ranges rather than hiding them.
    selected = select_queries(q, a.max_labels)
    selected['validation'] = public_validation(selected)
    log(kind='selected', summary=summary(selected), heldout=int(selected['validation'].sum()),
        iteration_quantiles=torch.quantile(selected['capture_iteration'].float(), torch.tensor([0., .5, 1.])).tolist())
    search = SelectiveSearch(d, t, net, refresh=4, deep_updates=a.teacher_updates,
        proposal_path='artifacts/reference_hybrid152k/average_policy', stable_numerics=False)
    teacher = QueryTeacher(search, updates=a.teacher_updates, terminal_updates=512, terminal_cutoff=12)
    records = []
    if (out/'targets.pt').exists():
        old = torch.load(out/'targets.pt', map_location='cpu', weights_only=False)
        records = [old['queries']]
    completed = set()
    for r in records:
        completed.update(r['selected_id'].tolist())
    selected['selected_id'] = torch.arange(len(selected['last']))
    # Avoid accidental order bias: interleave broad cost zones, both query kinds,
    # and public-history holdout. Reserve equal compute, not just cheap labels.
    time_by_zone = [0.] * 4
    count_by_zone = [0] * 4
    groups = []
    for z in range(4):
        keys = sorted(set(int(v) for v in selected['last'].tolist() if zone(int(v)) == z))
        gen = torch.Generator().manual_seed(141821+z)
        keys = [keys[i] for i in torch.randperm(len(keys), generator=gen).tolist()]
        work = []
        for last in keys:
            ids = [i for i in range(len(selected['last'])) if int(selected['last'][i]) == last and i not in completed]
            pools = [[i for i in ids if int(selected['query_kind'][i]) == k and bool(selected['validation'][i]) == held]
                     for held in (True, False) for k in (0,1)]
            mixed = []
            for j in range(max(map(len, pools), default=0)):
                mixed.extend(p[j] for p in pools if j < len(p))
            if mixed:
                work.extend((last, ix) for ix in torch.tensor(mixed).split(teacher.batch(last)))
        groups.append(work)
    pointers = [0] * 4
    while any(pointers[z] < len(groups[z]) and time_by_zone[z] < a.teacher_seconds/4 for z in range(4)):
        for z in range(4):
            if pointers[z] >= len(groups[z]) or time_by_zone[z] >= a.teacher_seconds/4:
                continue
            last, ids = groups[z][pointers[z]]
            pointers[z] += 1
            rec, seconds = teacher.solve(selected, ids)
            rec['selected_id'] = selected['selected_id'][ids]
            rec['validation'] = selected['validation'][ids]
            rec['zone'] = torch.full((len(ids),), z, dtype=torch.long)
            records.append(rec)
            time_by_zone[z] += seconds
            count_by_zone[z] += len(ids)
            data = concatenate(records)
            save(out/'targets.pt', dict(queries=data, config=config, source_round=12,
                time_by_zone=time_by_zone, count_by_zone=count_by_zone))
            log(kind='teacher_batch', last=last, zone=z, rows=len(ids), batch_seconds=seconds,
                total=len(data['last']), time_by_zone=time_by_zone, count_by_zone=count_by_zone)
    teacher.clear()
    gc.collect()
    torch.cuda.empty_cache()
    data = concatenate(records)
    # A small independent 4x-update panel checks whether the target budget is
    # stable enough to interpret fitting. Never call it an exact neural oracle.
    comparisons = []
    panel_start = time.perf_counter()
    for z in range(4):
        possible = ((data['zone'] == z) & data['validation']).nonzero().flatten()
        if not len(possible):
            continue
        last = int(data['last'][possible[0]])
        ids = possible[data['last'][possible] == last][:4]
        teacher.updates = 4*a.teacher_updates
        search.deep_updates = teacher.updates
        teacher.terminal_updates = 2048
        rec, seconds = teacher.solve(data, ids)
        weights = hand_weights(d, rec['x'].cuda(), rec['y'].cuda())
        errors = sum(((rec[f'v{s}'].cuda()-data[f'v{s}'][ids].cuda()).square()*weights[s]).sum(1) for s in (0,1))/2
        comparisons.append(dict(zone=z, last=last, rows=len(ids), seconds=seconds,
            target_rmse=float(errors.mean().sqrt()), max_pbs_rmse=float(errors.sqrt().max())))
        save(out/f'stronger_zone{z}.pt', dict(ids=ids, queries=rec))
        atomic_json(out/'teacher_checks.json', comparisons)
        log(kind='teacher_check', **comparisons[-1])
        if time.perf_counter()-panel_start > a.check_seconds:
            break
    teacher.clear()
    log(kind='data_complete', rows=len(data['last']), heldout=int(data['validation'].sum()),
        time_by_zone=time_by_zone, checks=comparisons)
    atomic_json(out/'data_results.json', dict(rows=len(data['last']), heldout=int(data['validation'].sum()),
        summary=summary(data), time_by_zone=time_by_zone, checks=comparisons,
        seconds=time.perf_counter()-started, config=vars(a)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--opening-updates', type=int, default=1024)
    p.add_argument('--teacher-updates', type=int, default=1024)
    p.add_argument('--teacher-seconds', type=float, default=1000)
    p.add_argument('--max-labels', type=int, default=2048)
    p.add_argument('--check-seconds', type=float, default=240)
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    if a.launch:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        args = [v for v in sys.argv[1:] if v != '--launch']
        with (out/'runner.log').open('a') as f:
            proc = subprocess.Popen([sys.executable, '-u', __file__, *args], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        atomic_json(out/'pid.json', dict(pid=proc.pid))
        print(json.dumps(dict(pid=proc.pid)))
    else:
        try:
            run(a)
        except Exception:
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            atomic_json(out/'failed.json', dict(error=traceback.format_exc()))
            raise
