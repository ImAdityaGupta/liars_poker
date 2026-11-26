"""Finite gates and response-service benchmarks; no learning or full BR claim."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_exact_search import ExactHalfSearch
from scripts.pbs_half_four import FourPlyHalfSearch
from scripts.pbs_block_response_service import observe_block,BlockPopulation,BlockD1
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_block_d1_20261116')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-16_04-08-00_5v5_block_aware_d1.md')
PANEL=Path('artifacts/pbs_call_teacher_20261115/diagnosis/panel.pt')


def log(**v):
    v.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def note(text):
    with REPORT.open('a',encoding='utf8') as f:f.write('\n\n### '+time.strftime('%H:%M:%S UTC',time.gmtime())+'\n\n'+text+'\n')


def setup():
    assert torch.cuda.is_available(),'No CPU fallback'
    torch.set_num_threads(1);torch.manual_seed(161604)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    return game55('cuda')


def search(d,t,c,middle):
    cls=ExactHalfSearch if middle==2 else FourPlyHalfSearch
    return cls(d,t,HalfCallValue(d,t,c).eval(),refresh=1,adaptive=True,
               opening_updates=512,deep_updates=512,batches=(16,32,64))


def rows(last,n,device):
    q=torch.load(PANEL,map_location='cpu',weights_only=False)
    last=int(q['last'][(q['last']-last).abs().argmin()]);ids=torch.where(q['last']==last)[0]
    # Additional distinct rows are deterministic mixtures of real saved PBSs;
    # this tests batching, not the policy's visitation distribution.
    x,y=q['x'][ids],q['y'][ids]
    if len(ids)<n:
        weights=torch.linspace(.92,1,n)[:,None]
        ii=torch.arange(n)%len(ids)
        x=weights*x[ii]+(1-weights)/x.shape[1]
        y=weights*y[ii]+(1-weights)/y.shape[1]
    return last,x[:n].to(device),y[:n].to(device)


@torch.no_grad()
def parity(d,t,c):
    checks=[]
    for middle,last in ((2,35),(4,49)):
        s=search(d,t,c,middle);last,x,y=rows(last,2,d.device)
        T=8;tree=s.tree(last,0);draws=torch.tensor([3,7],device=d.device)
        r=s.solve(last,0,x,y,T,draws,values=False,trace=True)
        trace=r['trace'].reshape(T,2,tree.e,len(d));btrace=r['belief_trace'].reshape_as(trace)
        ones=torch.ones(T*2,len(d),device=d.device)
        reach=tree.reaches(trace.reshape(T*2,tree.e,len(d)),ones,ones)
        own=torch.where((tree.actors[tree.parent]==0)[None,:,None],reach[0][:,tree.parent],reach[1][:,tree.parent]).reshape_as(trace)
        expected=(trace*own*torch.arange(1,T+1,device=d.device)[:,None,None,None]).sum(0)/(T*(T+1)/2)
        expected=expected.cpu();pp=trace[draws-1,torch.arange(2,device=d.device)].cpu();bb=btrace[draws-1,torch.arange(2,device=d.device)].cpu()
        del r,trace,btrace,ones,reach,own;s.clear();gc.collect();torch.cuda.empty_cache()
        got=observe_block(s,last,x,y,T,draws,range(tree.e),range(tree.e),batch=2)
        errors=dict(mean=float((got.mean[got.inverse]-expected).abs().max()),
                    sampled=float((got.sampled-pp).abs().max()),belief=float((got.belief-bb).abs().max()))
        log(kind='parity_comparison',middle=middle,last=last,errors=errors)
        for a,b in ((got.mean[got.inverse],expected),(got.sampled,pp),(got.belief,bb)):
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        checks.append(dict(middle=middle,last=last,updates=T,errors=errors));log(kind='parity',**checks[-1])
        del s,got,tree;gc.collect();torch.cuda.empty_cache()
    atomic_json(OUT/'gate.json',dict(passed=True,checks=checks))


@torch.no_grad()
def timing(d,t,c):
    results=[]
    for target in (20,35):
        for batch in (1,4,16,32):
            n=max(16,batch);s=search(d,t,c,2);last,x,y=rows(target,n,d.device)
            tree=s.tree(last,0);edges=range(int(tree.degrees[0]))
            log(kind='batch_sweep',middle=2,last=last,batch=batch,past_states=n)
            got=observe_block(s,last,x,y,64,torch.full((n,),64),edges,[],batch=batch)
            r=dict(middle=2,last=last,batch=batch,past_states=n,unique=got.unique_rows,
                   updates=64,seconds=got.seconds,pbs_updates_per_second=got.unique_rows*64/got.seconds)
            results.append(r);atomic_json(OUT/'timings.json',results);log(kind='batch_done',**r)
            del s,got,tree;gc.collect();torch.cuda.empty_cache()
        choices=[r for r in results if r['last']==last]
        best=max(choices,key=lambda z:z['pbs_updates_per_second'])['batch']
        s=search(d,t,c,2);last,x,y=rows(target,16,d.device);tree=s.tree(last,0)
        got=observe_block(s,last,x,y,512,torch.full((16,),512),range(int(tree.degrees[0])),[],batch=min(best,16))
        r=dict(middle=2,last=last,batch=min(best,16),past_states=16,unique=got.unique_rows,
               updates=512,seconds=got.seconds,pbs_updates_per_second=got.unique_rows*512/got.seconds)
        results.append(r);atomic_json(OUT/'timings.json',results);log(kind='full_budget_done',**r)
        del s,got,tree;gc.collect();torch.cuda.empty_cache()
    lines=['GPU mean-query timing (includes setup, all iterations and extraction). Synthetic mixtures of saved PBSs test batch capacity; they are not a visitation sample.',
           '', '| Middle depth | Last claim index | Prior states | Batch | CFR updates | Seconds |', '|---|---:|---:|---:|---:|---:|']
    lines += [f"|{z['middle']}|{z['last']}|{z['past_states']}|{z['batch']}|{z['updates']}|{z['seconds']:.3f}|" for z in results]
    note('\n'.join(lines));return results


@torch.no_grad()
def boundary(d,t,c,updates=64,particles=4,depths=(2,4),tag='boundary'):
    results=[]
    # The expensive seat: P2 raises at the last action in a block, requesting
    # P1's fresh reply for EVERY legal raise. No action pruning.
    for middle in depths:
        s=search(d,t,c,middle);last,x,y=rows(35,1,d.device)
        root=sum(1<<i for i in (0,2,4,last))
        hid=root|sum(1<<(last+i) for i in range(1,middle))
        pop=BlockPopulation(s,0,updates=updates,particles=particles,batch=4 if middle==4 else 16,root_mean=False,log=log)
        pop.states[root]=(x.cpu().expand(particles,-1).clone(),y.cpu().expand(particles,-1).clone(),torch.ones(particles,len(d),dtype=torch.float64))
        attacker=BlockD1(pop);tick=time.perf_counter()
        log(kind='boundary_start',middle=middle,last=hid.bit_length()-1,raises=69-hid.bit_length(),updates=updates,past_states=particles)
        choices=attacker.choices([hid]);torch.cuda.synchronize();elapsed=time.perf_counter()-tick
        finite=attacker.q[hid][np.isfinite(attacker.q[hid])]
        assert finite.min()>-1e-8 and finite.max()<1+1e-8
        tick=time.perf_counter();again=attacker.choices([hid]);replay=time.perf_counter()-tick
        np.testing.assert_array_equal(choices,again)
        ess=np.concatenate(list(pop.ess.values()));positive=ess[ess>0]
        r=dict(middle=middle,last=hid.bit_length()-1,updates=updates,past_states=particles,
               legal_raises=69-hid.bit_length(),seconds=elapsed,replay_seconds=replay,
               block_observations=pop.observations,unique_rows=pop.unique_rows,
               query_seconds=pop.seconds,minimum_hand_ess=float(ess.min()),
               unsupported_fraction=float((ess==0).mean()),supported_ess_quantiles=np.quantile(positive,[0,.25,.5,.75,1]).tolist() if len(positive) else None)
        results.append(r);atomic_json(OUT/f'{tag}.json',results);log(kind='boundary_done',**r)
        np.savez_compressed(OUT/f'{tag}_{middle}.npz',q=attacker.q[hid],choices=choices)
        del s,pop,attacker;gc.collect();torch.cuda.empty_cache()
    note(f'Boundary-query panel: all legal raises, all246 attacker hands,{updates} CFR updates and{particles} sampled past states. Timings are a feasibility pilot, not whole-game D1 exploitability.\n\n'+
         '\n'.join(f"- Middle depth{z['middle']}: {z['seconds']:.2f}s cold; {z['replay_seconds']:.6f}s cached; {z['unique_rows']} unique solve rows." for z in results))


def main(production_boundary=False):
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    log(kind='waiting_for_gpu')
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert json.loads(Path('artifacts/pbs_half_four_20261116/results.json').read_text())['complete']
    d,t,c=setup();log(kind='starting')
    if production_boundary:
        assert json.loads((OUT/'gate.json').read_text())['passed']
        boundary(d,t,c,512,4,tag='boundary_512_p4')
        boundary(d,t,c,512,16,depths=(2,),tag='boundary_512_p16')
        log(kind='complete',phase='full_budget_boundary');return
    parity(d,t,c);note('GPU checks passed: exact fresh-iterate moments and selected current/average-belief rows match the deployed solvers at both tested depths.')
    timing(d,t,c);boundary(d,t,c);log(kind='complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--production-boundary',action='store_true');args=parser.parse_args()
    try:main(args.production_boundary)
    except Exception:
        log(kind='failed',error=traceback.format_exc());raise
