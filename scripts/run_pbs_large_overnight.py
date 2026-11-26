"""Build the retained 3.12M-edge opening, then continuously tighten own-D1 panels."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'large_opening_20261125'
SMOKE = LAB/'large_solver_20261125/growth_fast16'
from scripts.control_pbs_leaf_study import atomic, utc


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def event(**data):
    row = dict(utc=utc(), **data)
    atomic(OUT/'status.json', row)
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def recipe():
    from scripts.run_pbs_five_search import signatures, SOURCE
    files = ['pbs_large_choice.py', 'pbs_large_tree.py', 'pbs_large_growth.py',
             'pbs_large_choice_export.py', 'pbs_large_search.py', 'run_pbs_large_overnight.py',
             'pbs_minraise_d1.py', 'pbs_hybrid_rollout_controls.py']
    hashes = signatures()
    hashes.update({n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in files})
    source = read(SMOKE/'checkpoint.pt.json')
    assert source['identity'] == dict(smoke='growth_fast16',extra=2097152,stages=16)
    assert source['counter'] == 32
    return dict(version=1, source_checkpoint=source,
        matrix_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), code=hashes,
        opening=dict(depth=4,extra_edges=2097152,stages=16,selection_updates=16,
                     selection='50/25/25 ordinary/P1-BR/P2-BR, no floor',updates=[4096,8192]),
        later=dict(depth=2,extra_edges=65536,stages=4,selection_updates=16,updates=1024,
                   selection='ordinary entering reach, no floor',terminal_cutoff=10,max_depth=8),
        execution='commit until solved frontier; inherited root gadget',
        averaging='linear own reach; retain real-action regrets and restart average after growth',
        evaluation=dict(prefixes=[0,1,2],control='hybrid152k 256 rollouts, fixed coefficient 1',
                        integrated_hands=True,seed=2026112400))


def manifest():
    expected = recipe()
    previous = read(OUT/'manifest.json')
    if previous:
        assert previous == expected, 'Frozen policy identity changed'
    else:
        atomic(OUT/'manifest.json', expected)
    return expected


def plan_identity(man, updates):
    return dict(recipe=man,final_updates=updates)


def opening_telemetry(engine):
    from liars_poker.env import rules_for_spec
    from scripts.pbs55_runtime import SPEC
    from scripts.pbs_deviation_allocation import opening_rows,summarize_opening
    categories=[kind for kind,_ in rules_for_spec(SPEC).claims]
    avg,current,weights=opening_rows(engine)
    return dict(average=summarize_opening(avg,weights,categories),
                current=summarize_opening(current,weights,categories))


def build():
    import torch
    from scripts.run_pbs_five_search import setup,clean,checkpoint_load,checkpoint_save
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_growth import restore_large
    from scripts.pbs_large_choice_export import export_large_engine
    from scripts.pbs_sog_committed import save_plan
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    man = manifest()
    cp = OUT/'checkpoint.pt.zst'
    with torch.no_grad():
        d,t,c,net = setup()
        x = d.new_full((1,len(d)),1/len(d))
        for target in (4096,8192):
            folder = OUT/f'opening_{target}'
            saved = read(folder/'complete.json')
            if saved:
                assert saved['identity'] == plan_identity(man,target)
                continue
            event(stage='loading_resumable_checkpoint',target=target)
            state = checkpoint_load(cp,man)
            if state is None:
                state = checkpoint_load(SMOKE/'checkpoint.pt.zst',man['source_checkpoint']['identity'])
            assert state is not None and state['counter'] <= target
            ext,used,stages = state['extensions'],state['used'],state['stages']
            tree = LargeTree(t.shape[-1],-1,0,d.device,4,ext)
            e = LargeChoiceEngine(tree,d,t,net=net,graph=True)
            e.leaf_rows = 65536
            e.compile(x,x)
            restore_large(e,state)
            del state
            clean()
            begin = int(e.counter)
            started = time.perf_counter()
            # Save every 2,048 updates; publish progress/behaviour every 128.
            while int(e.counter) < target:
                e.advance(min(128,target-int(e.counter)))
                torch.cuda.synchronize()
                n = int(e.counter)
                elapsed = time.perf_counter()-started
                row = dict(update=n,target=target,edges=tree.e,seconds=elapsed,
                    seconds_per_update=elapsed/max(1,n-begin),
                    **opening_telemetry(e))
                with (OUT/'opening_curve.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                event(stage='opening_cfr',**row)
                if n == target or n//2048 > (n-128)//2048:
                    event(stage='saving_checkpoint',update=n,target=target,edges=tree.e)
                    checkpoint_save(cp,e,ext,16,used,stages,man)
                    assert read(cp.with_suffix('.json')).get('counter') == n, 'Checkpoint was not saved'
            event(stage='exporting_opening',update=target,edges=tree.e)
            plan = export_large_engine(e,0,dict(updates=target,edges=tree.e,
                final_phase_seconds=time.perf_counter()-started,stages=stages))
            del e,tree
            clean()
            receipt = save_plan(folder,plan,plan_identity(man,target))
            del plan
            clean()
            event(stage='opening_saved_and_verified',update=target,
                  bytes=sum(v['compressed_bytes'] for v in receipt['arrays'].values()))
    event(stage='build_complete',updates=8192)


def score(target, *, games=0):
    import numpy as np
    import torch
    from scripts.run_pbs_five_search import setup
    from scripts.run_pbs_minraise_d1 import records,summarize
    from scripts import run_pbs_c4_hybrid as loader
    from scripts.pbs_large_search import LargeChoiceSearch
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    man = manifest()
    d,t,c,net = setup()
    loader.OUT = OUT
    event(stage='loading_opening_for_evaluation',opening_updates=target)
    plan = loader.native_plan(OUT/f'opening_{target}',plan_identity(man,target))
    context = {}
    def progress(data):
        event(stage='later_search',opening_updates=target,**context,**data)
    search = LargeChoiceSearch(d,t,net,updates=1024,extra_edges=65536,
                               passes=4,selection_updates=16,progress=progress)
    policies = [CommittedPolicy(search,s,plan.block(s),max_blocks=32) for s in (0,1)]
    d1 = [StableActualD1(p) for p in policies]
    attackers = {n:[MinRaiseD1(p,n,base=b) for p,b in zip(policies,d1)] for n in (0,1,2)}
    class Controls(HybridRolloutControls):
        prefix = 0
        attacker_seat = -1
        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            if actor == self.attacker_seat and all(int(h).bit_count()//2 < self.prefix for h in histories):
                assert bool(((probabilities>0).sum(-1)==1).all())
                return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
            return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)
    control = Controls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),
                       t,counts=(256,),seed=2026112400,inference_rows=16384)
    rows = {n:[records(OUT/f'eval_{target}'/f'n{n}',s) for s in (0,1)] for n in (0,1,2)}
    with torch.no_grad():
        for i in range(min(len(rs) for panel in rows.values() for rs in panel),games):
            for n in (0,1,2):
                for s in (0,1):
                    if i < len(rows[n][s]):
                        continue
                    assert i == len(rows[n][s])
                    seed = 2026112400+s*1000003+i*1009
                    control.generator.manual_seed(seed+70000000)
                    control.prefix,control.attacker_seat = n,1-s
                    players = [attackers[n][s],attackers[n][s]]
                    players[s] = policies[s]
                    context.update(prefix=n,seat=s,completed=i,requested=games)
                    event(stage='scoring_trajectory',opening_updates=target,**context)
                    began = time.perf_counter()
                    before = policies[s].solves
                    cb = control.seconds
                    row = play(d,t,players,np.random.default_rng(seed),control=control,tracked=s)
                    assert np.isfinite(row['controlled']) and -1e-6 <= row['score'] <= 1+1e-6
                    row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-began,
                        new_solves=policies[s].solves-before,control_seconds=control.seconds-cb,
                        **path_details(row['actions'],s,policies[s].opening,n))
                    folder = OUT/f'eval_{target}'/f'n{n}'
                    atomic(folder/'records'/f'p{s+1}_{i:07d}.json',row)
                    rows[n][s].append(row)
                    result = summarize(rows[n],games)
                    result.update(opening_updates=target,prefix=n,utc=utc())
                    atomic(folder/'result.json',result)
                    event(stage='evaluation',opening_updates=target,**context,
                          finished=i+1,last_seconds=row['seconds'],scores=result['scores'],gap=result['gap'])
    event(stage='panel_batch_complete',opening_updates=target,requested=games)


def supervise():
    import fcntl
    import shutil
    lock = (OUT/'owner.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',dict(pid=os.getpid(),utc=utc()))
    def child(args,label):
        failures = 0
        while True:
            event(stage='starting_worker',task=label)
            with (OUT/f'{label}.log').open('a') as f:
                p = subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_large_overnight',*args],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
            atomic(OUT/'worker.json',dict(pid=p.pid,task=label,utc=utc()))
            code = p.wait()
            if code == 0:
                return
            failures += 1
            if failures >= 3 or shutil.disk_usage(OUT).free < 2*2**30:
                raise RuntimeError(f'{label} failed (exit {code}); all completed progress retained')
            event(stage='worker_retry',task=label,attempt=failures,exit_code=code)
            time.sleep(20)
    child(['--build'],'build')
    # Both checkpoints get a moderate complete panel before precision top-ups.
    count = 16
    while True:
        atomic(OUT/'queue.json',dict(stage='evaluating',targets=[8192,4096],
            prefixes=[0,1,2],games_per_seat=count,indefinite=True,utc=utc()))
        for target in (8192,4096):
            child(['--score',str(target),'--games',str(count)],f'score_{target}')
        count = 64 if count == 16 else count+64


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--launch',action='store_true')
    p.add_argument('--build',action='store_true')
    p.add_argument('--score',type=int,choices=[4096,8192])
    p.add_argument('--games',type=int,default=16)
    a = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        manifest()
        with (OUT/'queue.log').open('a') as f:
            proc = subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_large_overnight'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=proc.pid,utc=utc()))
        print(json.dumps(dict(pid=proc.pid,output=str(OUT))))
    elif a.build:
        build()
    elif a.score:
        score(a.score,games=a.games)
    else:
        supervise()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        event(stage='failed',error=traceback.format_exc())
        raise
