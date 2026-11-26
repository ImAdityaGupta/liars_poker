"""Five frozen-M search candidates; save openings once, score round-robin forever."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import numpy as np
import torch
import zstandard as zstd
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
from scripts.pbs_gsg_search import GSGTree, select_growth
from scripts.pbs_sog import retain_growth_state
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine, FastExplicitChoiceSearch
from scripts.pbs_sog_committed import CommittedPlan, CommittedPolicy, MemoryChoiceEngine, export_engine, save_plan, load_plan
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_evaluation import play
from scripts.run_pbs_sog import stats

LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'five_search_20261124'
SOURCE = LAB/'matrix_fit_review_20261122/projected_payoff.pt'
REPORT = ROOT/'docs/experiments/showdown_rank6/2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md'
SPECS = [
    dict(name='c1_commit256k', label='256k opening; commit to frontier', plan='opening256k', depth=2, extra=262144, passes=2, later=4096),
    dict(name='c2_uniform4', label='Uniform four-ply opening', plan='opening4ply', depth=4, extra=0, passes=0, later=4096),
    dict(name='c3_later64k', label='256k opening; later 64k expansions', plan='opening256k', depth=2, extra=262144, passes=2, later=65536),
    dict(name='c4_uniform4_plus1m', label='Four-ply opening + 1M extra edges', plan='opening4ply_plus1m', depth=4, extra=1048576, passes=2, later=4096),
    dict(name='c5_grow16', label='256k opening; 16 solve-grow stages', plan='opening256k_grow16', depth=2, extra=262144, passes=16, later=4096),
]
CONTEXT = {}


@torch.no_grad()
def transfer_fast(old, new):
    """Same action-regret transfer, with bulk CPU indexing instead of GPU .item loops."""
    for seat in (0, 1):
        oe = old.tree.seat_edges[seat]
        ne = new.tree.seat_edges[seat]
        op = old.tree.parent[oe].cpu().tolist()
        oc = old.tree.column[oe].cpu().tolist()
        np_ = new.tree.parent[ne].cpu().tolist()
        nc = new.tree.column[ne].cpu().tolist()
        table = {(old.tree.masks[p] << 7) | c: i for i, (p, c) in enumerate(zip(op, oc))}
        pairs = [(table[key], i) for i, (p, c) in enumerate(zip(np_, nc))
                 if (key := (new.tree.masks[p] << 7) | c) in table]
        for start in range(0, len(pairs), 16384):
            aa, bb = zip(*pairs[start:start+16384])
            new.reg[seat][:, list(bb)] = old.reg[seat][:, list(aa)].to(new.reg[seat].device)
        new.p[seat].copy_(new.normalize(new.reg[seat], seat))
    new.gadget_reg.copy_(old.gadget_reg)
    new.gadget_p.copy_(old.gadget_p)


def event(**value):
    row = dict(utc=utc(), **CONTEXT)
    row.update(value)
    atomic(OUT/'status.json', row)
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def signatures():
    names = ['run_pbs_five_search.py', 'pbs_sog_committed.py', 'pbs_sog.py', 'pbs_sog_explicit_choice.py',
             'pbs_sog_fast_choice.py', 'pbs_gsg_search.py', 'pbs_sog_stable_d1.py',
             'pbs_sog_evaluation.py', 'pbs_repair_search.py', 'pbs_rectangular_search.py']
    return {n: hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def plan_identity(spec, net, updates):
    return dict(version=1, source=hashlib.sha256(net.call_payoff.cpu().numpy().tobytes()).hexdigest(),
                depth=spec['depth'], extra=spec['extra'], passes=spec['passes'],
                selection_updates=16, updates=updates, max_depth=8, exploration_floor=.01,
                averaging='linear own-reach; reset after each expansion; retain action regrets',
                code=signatures())


def checkpoint_save(path, e, extensions, stage, used, stages, identity_):
    # One rolling construction checkpoint across the queue. Completed openings
    # have independent lossless caches; overwriting this scratch file loses none.
    state = dict(identity=identity_, extensions=extensions, stage=stage, used=used, stages=stages,
                 counter=int(e.counter), reg=[v.cpu() for v in e.reg],
                 sums=[v.cpu() for v in e.sums], choice_reg=e.choice_reg.cpu(),
                 choice_sum=e.choice_sum.cpu(), gadget_reg=e.gadget_reg.cpu(),
                 gadget_p=e.gadget_p.cpu(), gadget_sum=e.gadget_sum.cpu())
    tmp = path.with_suffix('.tmp')
    limit=shutil.disk_usage(path.parent).free-2*2**30
    class LimitedWriter:
        def __init__(self, f):self.f,self.size=f,0
        def write(self, data):
            if self.size+len(data)>limit:raise OSError('construction checkpoint space budget')
            n=self.f.write(data);self.size+=n;return n
        def flush(self):self.f.flush()
    try:
        with tmp.open('wb') as f:
            with zstd.ZstdCompressor(level=1, threads=2).stream_writer(LimitedWriter(f),closefd=False) as writer:
                torch.save(state, writer)
    except (OSError,RuntimeError) as error:
        if tmp.exists():tmp.unlink()
        if 'space budget' in str(error) or shutil.disk_usage(path.parent).free<2.1*2**30:
            event(stage='checkpoint_space_limit',retained_previous=path.exists(),update=int(e.counter))
            return
        raise
    tmp.replace(path)
    atomic(path.with_suffix('.json'), dict(identity=identity_, counter=int(e.counter),
                                          bytes=path.stat().st_size, utc=utc()))


def checkpoint_load(path, identity_):
    info = path.with_suffix('.json')
    if not path.exists() or not info.exists() or json.loads(info.read_text())['identity'] != identity_:
        return None
    with path.open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as reader:
            data = io.BytesIO(reader.read())
    result = torch.load(data, map_location='cpu', weights_only=False)
    assert result['identity'] == identity_
    return result


def restore_checkpoint(e, state):
    for name in ('reg', 'sums'):
        for dst, src in zip(getattr(e, name), state[name]):
            dst.copy_(src)
    for name in ('choice_reg', 'choice_sum', 'gadget_reg', 'gadget_p', 'gadget_sum'):
        getattr(e, name).copy_(state[name])
    e.counter.fill_(state['counter'])
    for seat in (0,1):e.p[seat].copy_(e.normalize(e.reg[seat],seat))
    e.update_choice_policy()


@torch.no_grad()
def build_plan(spec, d, t, net, updates=4096, *, folder=None, checkpoint=True):
    folder = folder or OUT/'openings'/spec['plan']
    ident = plan_identity(spec, net, updates)
    if (folder/'complete.json').exists():
        event(stage='opening_reused', candidate=spec['name'], opening=spec['plan'])
        return load_plan(folder, ident)
    if shutil.disk_usage(OUT).free < 6*2**30:
        raise RuntimeError('Opening construction needs at least 6 GiB free; no existing files deleted')
    cp_path = OUT/'construction_checkpoint.pt.zst'
    state = checkpoint_load(cp_path, ident) if checkpoint else None
    x = d.new_full((1, len(d)), 1/len(d))
    extensions = state['extensions'] if state else []
    used = state['used'] if state else 0
    stages = state['stages'] if state else []
    start_stage = state['stage'] if state else 0
    previous = None
    began = time.perf_counter()
    for stage in range(start_stage, spec['passes']+1):
        event(stage='building_tree', candidate=spec['name'], growth_stage=stage,
              growth_stages=spec['passes'], added_edges=used)
        tr = GSGTree(t.shape[-1], -1, 0, d.device, spec['depth'], extensions)
        # The two-million-edge tree fits eager CUDA, but CUDA graph capture's
        # additional private pool can exceed 32 GiB. Retain graphs below this
        # threshold; the same GPU arithmetic is used for the large tree.
        graph_enabled = d.is_cuda and tr.e < 2000000
        e = MemoryChoiceEngine(tr, d, t, net=net, graph=graph_enabled)
        e.compile(x, x)
        if state is not None:
            restore_checkpoint(e, state)
            event(stage='opening_resumed', candidate=spec['name'], update=int(e.counter), edges=tr.e)
            del state
            state = None
        elif previous is not None:
            transfer_fast(previous, e)
            del previous
            previous = None
            gc.collect()
        if stage < spec['passes']:
            tic = time.perf_counter()
            e.advance(16)
            # This graph will never be replayed after topology growth. Release
            # its private temporary pool before computing selection reaches.
            e.close()
            clean()
            # Growth needs average reach only. Full value/BR backups here were
            # discarded in the older implementation and needlessly expensive.
            p = e.average()
            reach = e.reaches(p, *e.entered(average=True))
            ids = tr.boundary
            mass = ((reach[0][:, ids] @ d) * reach[1][:, ids]).sum(-1)
            mass = mass + .01*mass.sum(1, keepdim=True)/max(1, len(ids))
            new, cost, detail = select_growth(tr, mass, torch.zeros_like(mass),
                spec['extra']*(stage+1)//spec['passes']-used, 8, share=0.)
            extensions.extend(new)
            used += cost
            row = dict(growth_stage=stage, edges=tr.e, added=cost, added_total=used,
                       seconds=time.perf_counter()-tic, **detail)
            stages.append(row)
            event(stage='growth_complete', candidate=spec['name'], **row)
            del p, reach, mass
            previous = retain_growth_state(e)
            if tr.e > 500000:
                # Only needed once at the next expansion. Keep the previous
                # tree's regrets off GPU while allocating/capturing the new one.
                previous.reg = [v.cpu() for v in previous.reg]
            e.close()
            del e, tr
            clean()
            continue
        count = int(e.counter)
        while count < updates:
            n = min(128, updates-count)
            tic = time.perf_counter()
            e.advance(n)
            if d.is_cuda:
                torch.cuda.synchronize()
            count += n
            event(stage='opening_solve', candidate=spec['name'], update=count, updates=updates,
                  edges=tr.e, growth_stages=spec['passes'], seconds=time.perf_counter()-began,
                  updates_per_second=n/(time.perf_counter()-tic),
                  gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30 if d.is_cuda else 0.)
            if checkpoint and count % 1024 == 0 and count < updates:
                checkpoint_save(cp_path, e, extensions, stage, used, stages, ident)
        metrics = dict(seconds=time.perf_counter()-began, edges=tr.e, nodes=tr.n,
                       updates=int(e.counter), stages=stages, terminal=not len(tr.boundary),
                       depth=spec['depth'], added_edges=used, cuda_graph=graph_enabled, boundary_depths=sorted({tr.masks[i].bit_count() for i in tr.boundary.cpu().tolist()}))
        event(stage='exporting_opening', candidate=spec['name'], edges=tr.e)
        plan = export_engine(e, 0, metrics)
        del e, tr
        clean()
        event(stage='saving_opening', candidate=spec['name'])
        receipt = save_plan(folder, plan, ident)
        # The verified full plan supersedes this job's temporary construction
        # checkpoint. No completed policy or pre-existing artifact is removed.
        if checkpoint and cp_path.exists():
            cp_path.unlink()
            cp_path.with_suffix('.json').unlink(missing_ok=True)
        size = sum(v['compressed_bytes'] for v in receipt['arrays'].values())
        event(stage='opening_saved', candidate=spec['name'], bytes=size, seconds=metrics['seconds'],
              disk_free_gib=shutil.disk_usage(OUT).free/2**30)
        return plan


def score_record(folder, seat, index):
    path = folder/'records'/f'p{seat+1}_{index:07d}.json'
    return json.loads(path.read_text()) if path.exists() else None


def publish(spec, target, histories):
    folder = OUT/spec['name']
    scores = {f'P{s+1}': stats([r['controlled'] for r in histories[s]]) if histories[s] else None for s in (0, 1)}
    both = all(scores.values())
    gap = 100-sum(s['win_percent'] for s in scores.values()) if both else None
    ci = None
    if both and all(s.get('ci95') for s in scores.values()):
        half = np.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in scores.values()])
        ci = [gap-float(half), gap+float(half)]
    result = dict(utc=utc(), candidate=spec['name'], scores=scores, gap=gap, gap_ci=ci,
                  requested=target, metric='own_D1_against_actual_deterministic_committed_policy',
                  complete=all(len(h)>=target for h in histories),
                  trajectories=sum(map(len, histories)),
                  seconds=sum(r.get('seconds',0) for hs in histories for r in hs))
    atomic(folder/'result.json', result)
    return result


def report(result):
    def cell(s):
        ci = s['ci95']
        return f"{s['win_percent']:.3f}% [{ci[0]:.3f}, {ci[1]:.3f}]"
    with REPORT.open('a', encoding='utf8') as f:
        f.write(f"\n\n### {utc()} — {result['candidate']}\n\n")
        f.write('| Trajectories per seat | P1 win vs own D1 | P2 win vs own D1 | D1 gap |\n|---:|---:|---:|---:|\n')
        ci = result['gap_ci']
        f.write(f"| {result['requested']} | {cell(result['scores']['P1'])} | {cell(result['scores']['P2'])} | {result['gap']:.3f} pp [{ci[0]:.3f}, {ci[1]:.3f}] |\n")


@torch.no_grad()
def evaluate(spec, plan, d, t, net, hybrid, target, runtime=None):
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    folder = OUT/spec['name']
    folder.mkdir(exist_ok=True)
    if runtime is None:
        search = FastExplicitChoiceSearch(d, t, net, updates=512, extra_edges=spec['later'])
        policies = [CommittedPolicy(search, s, plan.block(s), max_blocks=128) for s in (0,1)]
        attackers = [StableActualD1(p) for p in policies]
        controls = HybridRolloutControls(hybrid, t, counts=(256,), seed=2026112400, inference_rows=16384)
        histories = [[], []]
        for s in (0, 1):
            i = 0
            while (row := score_record(folder, s, i)) is not None:
                histories[s].append(row)
                i += 1
        runtime = policies, attackers, controls, histories
    policies, attackers, controls, histories = runtime
    for i in range(min(map(len, histories)), target):
        for s in (0, 1):
            if i < len(histories[s]):
                continue
            assert len(histories[s]) == i
            seed = 2026112400+s*1000003+i*1009
            controls.generator.manual_seed(seed+70000000)
            players = [attackers[s], attackers[s]]
            players[s] = policies[s]
            started = time.perf_counter()
            before = policies[s].solves
            row = play(d, t, players, np.random.default_rng(seed), control=controls, tracked=s)
            row.update(seat=s, index=i, seed=seed, seconds=time.perf_counter()-started,
                       new_solves=policies[s].solves-before)
            atomic(folder/'records'/f'p{s+1}_{i:07d}.json', row)
            histories[s].append(row)
            with (folder/'matches.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            result = publish(spec, target, histories)
            event(stage='evaluation', candidate=spec['name'], seat=s, completed=i+1,
                  requested=target, score=result['scores'][f'P{s+1}'], gap=result['gap'],
                  gap_ci=result['gap_ci'], last_game_seconds=row['seconds'],
                  disk_free_gib=shutil.disk_usage(OUT).free/2**30)
    result = publish(spec, target, histories)
    report(result)
    return runtime


def setup():
    from scripts.benchmark_pbs_block_d1 import setup as base
    from scripts.pbs_sog_learning_lab import model
    d, t, c = base()
    state = torch.load(SOURCE, map_location='cpu', weights_only=False)
    net = model(d,t,c,'matrix_choice',state=state['model']).requires_grad_(False)
    net.prepare()
    return d, t, c, net


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock=(OUT/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    d,t,c,net = setup()
    if a.mode == 'stress':
        scratch=(OUT/'smoke').resolve()
        assert scratch.parent==OUT.resolve() and scratch.name=='smoke'
        if scratch.exists():shutil.rmtree(scratch)
        specs = [SPECS[a.candidate-1]] if a.candidate else SPECS
        for spec in specs:
            CONTEXT.update(candidate=spec['name'])
            plan = build_plan(spec,d,t,net,updates=8,folder=OUT/'smoke'/spec['plan'],checkpoint=False)
            assert all(torch.isfinite(p).all() for p in plan.p)
            atomic(OUT/f"stress_{spec['name']}.json",dict(passed=True,utc=utc(),metrics=plan.metrics))
            del plan
            clean()
        # These are only newly generated eight-update smoke caches. The durable
        # production openings and every pre-existing experiment stay untouched.
        scratch=(OUT/'smoke').resolve()
        assert scratch.parent==OUT.resolve() and scratch.name=='smoke'
        shutil.rmtree(scratch)
        return
    assert json.loads((OUT/'validation.json').read_text())['passed'], 'Validation gate missing'
    assert all((OUT/f"stress_{s['name']}.json").exists() for s in SPECS), 'Real-size smoke gate missing'
    from scripts.pbs55_runtime import Opponent55
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    identities={s['name']:dict(spec=s,opening=plan_identity(s,net,4096),later_updates=512,
                               execution='commit_to_frontier_then_previous_own_action_gadget',
                               attacker='StableActualD1',control='hybrid256_coefficient1') for s in SPECS}
    for spec in SPECS:
        folder=OUT/spec['name'];folder.mkdir(exist_ok=True)
        path=folder/'manifest.json'
        if path.exists():assert json.loads(path.read_text())==identities[spec['name']], 'Frozen identity mismatch'
        else:atomic(path,identities[spec['name']])
    active=json.loads((LAB/'dashboard_active.json').read_text())
    active.update(phase='studies',study=OUT.name,pause_kind='checkpoint',
                  study_description='Five frozen-M committed searches: one initial pass, then indefinite own-D1 top-ups.')
    atomic(LAB/'dashboard_active.json',active)
    runtimes={};plans={};target=64;cycle=1
    while True:
        for spec in SPECS:
            CONTEXT.update(candidate=spec['name'],cycle=cycle,target_per_seat=target)
            atomic(OUT/'queue.json',dict(stage='running',pid=os.getpid(),utc=utc(),
                candidate=spec['name'],cycle=cycle,target_per_seat=target,indefinite=True,
                order=[s['name'] for s in SPECS]))
            if spec['plan'] not in plans:
                plans[spec['plan']]=build_plan(spec,d,t,net)
            runtimes[spec['name']]=evaluate(spec,plans[spec['plan']],d,t,net,hybrid,target,runtimes.get(spec['name']))
        target+=64;cycle+=1


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['run','stress'],default='run')
    p.add_argument('--candidate',type=int,default=0)
    a=p.parse_args()
    try:main(a)
    except BaseException:
        OUT.mkdir(parents=True,exist_ok=True)
        event(stage='failed',error=traceback.format_exc())
        atomic(OUT/'queue.json',dict(stage='failed',utc=utc(),error=traceback.format_exc()))
        raise
