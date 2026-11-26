"""Finite C4/H152 matches, retaining and resuming the running D1 queue."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
FIVE=LAB/'five_search_20261124'
OUT=FIVE/'c4_vs_hybrid152'


def native_plan(folder, expected):
    """Same verified tensors as load_plan; native zstd avoids slow Python decoding."""
    import hashlib
    import numpy as np
    import torch
    from scripts.pbs_sog_committed import CommittedPlan
    record=json.loads((folder/'complete.json').read_text())
    assert record['identity']==expected
    path=folder/'metadata.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record['metadata_sha256']
    obj=CommittedPlan.__new__(CommittedPlan)
    obj.__dict__.update(torch.load(path,map_location='cpu',weights_only=False))
    for name in ('p','own','bounds'):
        values=[]
        for seat in (0,1):
            key=f'{name}{seat}';spec=record['arrays'][key];started=time.perf_counter()
            atomic(OUT/'status.json',dict(stage='loading_cached_opening',array=key,utc=utc()))
            arr=np.empty(spec['shape'],dtype=spec['dtype']);view=memoryview(arr.reshape(-1)).cast('B')
            with subprocess.Popen(['zstd','-q','-dc',str(folder/f'{key}.zst')],stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
                offset=0
                while offset<len(view):
                    n=child.stdout.readinto(view[offset:offset+16*2**20])
                    if not n:raise RuntimeError(f'Truncated {key}: '+child.stderr.read().decode())
                    offset+=n
                assert not child.stdout.read(1),f'Extra bytes in {key}'
                assert child.wait()==0,child.stderr.read().decode()
            assert hashlib.sha256(view).hexdigest()==spec['sha256'],f'Changed {key}'
            values.append(torch.from_numpy(arr))
            print(json.dumps(dict(stage='array_loaded',array=key,seconds=time.perf_counter()-started,bytes=len(view))),flush=True)
        setattr(obj,name,values)
    return obj


def publish(records, target):
    import numpy as np
    from scripts.run_pbs_sog import stats
    scores={f'P{s+1}':stats([r['controlled'] for r in records[s]]) if records[s] else None for s in (0,1)}
    raw={f'P{s+1}':stats([r['score'] for r in records[s]]) if records[s] else None for s in (0,1)}
    row=dict(utc=utc(),scores=scores,raw=raw,requested=target,
             metric='C4_win_vs_fixed_H152_not_exploitability',
             seconds=sum(r['seconds'] for rs in records for r in rs),complete=all(len(rs)>=target for rs in records))
    if all(scores.values()):
        row['both_seats_mean']=sum(r['win_percent'] for r in scores.values())/2
        if all(r['ci95'] is not None for r in scores.values()):
            widths=[(r['ci95'][1]-r['ci95'][0])/2 for r in scores.values()]
            half=float(np.hypot(*widths)/2);m=row['both_seats_mean']
            row['both_seats_ci']=[m-half,m+half]
    atomic(OUT/'result.json',row)
    return row


def score(a):
    import hashlib
    import numpy as np
    import torch
    from scripts.run_pbs_five_search import setup, SPECS, plan_identity
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.pbs_sog_evaluation import play
    atomic(OUT/'status.json',dict(stage='loading_cached_opening',utc=utc()))
    d,t,c,net=setup();spec=SPECS[3]
    ident=plan_identity(spec,net,4096)
    ref=ROOT/'artifacts/reference_hybrid152k/average_policy'
    hashes={str(p.relative_to(ref)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ref.rglob('*')) if p.is_file()}
    manifest=dict(opening=ident,opponent='H152_published_152000_updates',opponent_hashes=hashes,
        later_updates=512,later_extra_edges=4096,execution='commit_to_frontier',
        control='H152_rollouts256_fixed_coefficient1',seed=2026112417)
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:atomic(path,manifest)
    plan=native_plan(FIVE/'openings'/spec['plan'],ident)
    search=FastExplicitChoiceSearch(d,t,net,updates=512,extra_edges=4096)
    policies=[CommittedPolicy(search,s,plan.block(s),max_blocks=256) for s in (0,1)]
    hybrid=Opponent55(ref)
    controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=2026112417,inference_rows=16384)
    # Check the exact reused opening and both actors before scoring.
    for h,s in [(0,0),(1,1)]:
        p=policies[s].tensor_probabilities([h],s)
        assert torch.isfinite(p).all() and p.min()>=0
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)),atol=1e-5,rtol=0)
    records=[[],[]]
    for s in (0,1):
        for f in sorted((OUT/'records').glob(f'p{s+1}_*.json')):
            row=json.loads(f.read_text());assert row['index']==len(records[s]);records[s].append(row)
    with torch.no_grad():
        for i in range(min(map(len,records)),a.games):
            for s in (0,1):
                if i<len(records[s]):continue
                seed=2026112417+s*1000003+i*1009
                controls.generator.manual_seed(seed+70000000)
                players=[hybrid,hybrid];players[s]=policies[s]
                before=policies[s].solves;started=time.perf_counter()
                row=play(d,t,players,np.random.default_rng(seed),control=controls,tracked=s)
                assert 0<=row['score']<=1+1e-6 and np.isfinite(row['controlled'])
                row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-started,new_solves=policies[s].solves-before)
                atomic(OUT/'records'/f'p{s+1}_{i:07d}.json',row);records[s].append(row)
                with (OUT/'matches.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                result=publish(records,a.games)
                status=dict(stage='evaluating',utc=utc(),seat=s,completed=i+1,requested=a.games,last_seconds=row['seconds'])
                atomic(OUT/'status.json',status)
                if (i+1)%8==0:print(json.dumps(dict(**status,result=result)),flush=True)
    atomic(OUT/'status.json',dict(stage='complete',utc=utc(),requested=a.games))


def own(a):
    def interrupted(signum, frame):raise KeyboardInterrupt(f'Owner signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    lock=(OUT/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    worker=json.loads((FIVE/'supervisor.json').read_text())['child']
    assert same(worker) and 'run_pbs_five_search.py' in ' '.join(worker['command'])
    assert identity(worker['pid'])['state'] not in ('T','t'),'Queue already suspended by another owner'
    receipt=dict(stage='pausing_own_d1',utc=utc(),worker=worker,owner=identity(os.getpid()),resumed=False)
    atomic(OUT/'owner.json',receipt)
    child=None
    try:
        os.kill(worker['pid'],signal.SIGSTOP)
        for _ in range(100):
            if identity(worker['pid'])['state'] in ('T','t'):break
            time.sleep(.05)
        else:raise RuntimeError('D1 queue did not suspend')
        with (OUT/'score.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--score','--games',str(a.games)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f)
            receipt.update(stage='running',child=identity(child.pid));atomic(OUT/'owner.json',receipt)
            code=child.wait()
        if code:raise RuntimeError(f'C4/H152 scorer exited {code}; retained records; see score.log')
        receipt.update(stage='complete')
    except BaseException:
        receipt.update(stage='failed',error=traceback.format_exc())
        if child is not None and child.poll() is None:
            child.terminate();child.wait(timeout=30)
        raise
    finally:
        if same(worker):os.kill(worker['pid'],signal.SIGCONT)
        receipt.update(resumed=True,resumed_utc=utc());atomic(OUT/'owner.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=512)
    p.add_argument('--launch',action='store_true');p.add_argument('--score',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'owner.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--games',str(a.games)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        time.sleep(.5);assert child.poll() is None
        print(json.dumps(identity(child.pid)))
    elif a.score:score(a)
    else:own(a)
