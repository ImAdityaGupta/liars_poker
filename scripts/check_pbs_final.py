"""Numerical and full-size engineering gates for the combined candidate."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import time
import torch
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,clean,event
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_continuation_game_engine import ContinuationGameEngine,export_game_engine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_final_engine import HostAverageGameEngine,RegularizedGameEngine,FinalSearch
from scripts.pbs_sog_committed import save_plan,load_plan
from scripts.pbs_regularized_gadget import RegularizedEngine,RegularizedSummary

@torch.no_grad()
def small():
    d,t,c,net,_=load('game',128);torch.manual_seed(271126)
    rows=[]
    for actor in (0,1):
        tree=LargeTree(t.shape[-1],57,actor,d.device,2,[])
        x=torch.rand(2,len(d),device=d.device);x/=x.sum(-1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(-1,keepdim=True)
        values=[]
        for cls in (ContinuationGameEngine,HostAverageGameEngine):
            e=cls(tree,d,t,2,net=net,graph=True);e.leaf_rows=64;e.compile(x,y);e.advance(256);torch.cuda.synchronize()
            p,r,v,br=e.inspect();values.append(([z.cpu() for z in p],[z[:,0].cpu() for z in v],[z[:,0].cpu() for z in br]))
            if cls==HostAverageGameEngine:
                plan=export_game_engine(e,0,{})
                for a,b in zip(plan.p,values[-1][0]):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
                folder=OUT/f'final_checks/roundtrip_{actor}';receipt=save_plan(folder,plan,dict(test='host_average',actor=actor))
                restored=load_plan(folder,receipt['identity'])
                for a,b in zip(plan.bounds,restored.bounds):assert torch.equal(a,b)
                del plan,restored
            e.close();del e,p,r,v,br;clean()
        errors=[]
        for aa,bb in zip(values[0],values[1]):
            for a,b in zip(aa,bb):
                torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5);errors.append(float((a-b).abs().max()))
        # alpha=1 must reduce to the existing protected 2x2 solver.
        opts=dict(net=net,graph=True,protected=actor)
        comparison=[];optout=d.new_zeros(2,len(d))
        for cls,extra in [(ContinuationGameEngine,{}),(RegularizedGameEngine,dict(reference=y,alpha=1.))]:
            e=cls(tree,d,t,2,**opts,**extra);e.compile(x,y,optout);e.advance(64)
            comparison.append([z.cpu() for z in e.average()]);e.close();del e;clean()
        for a,b in zip(*comparison):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
        # G50 nonuniform reference, live 2x2 leaves, both protected orientations.
        e=RegularizedGameEngine(tree,d,t,2,**opts,reference=y,alpha=.5);e.compile(x,y,optout);e.advance(64)
        roots=e.entered();opponent=1-actor
        torch.testing.assert_close(roots[opponent],.5*e.base[opponent]*e.gadget_p[:,1]+.5*y,atol=2e-7,rtol=2e-6)
        p,r,v,br=e.inspect()
        joint=(roots[0]*(roots[1]@d.T)).sum(-1)
        assert all(torch.isfinite(z).all() for z in [*p,*v,*br])
        e.close();del e,p,r,v,br;clean()
        rows.append(dict(actor=actor,max_error=max(errors)))
    atomic(OUT/'final_checks/small.json',dict(passed=True,rows=rows));event(stage='final_small_checks_passed',rows=rows)

@torch.no_grad()
def large(arm,updates):
    d,t,c,net,_=load(arm,128);ext=read(OUT/'final_topology.json')['extensions']
    tree=LargeTree(t.shape[-1],-1,0,d.device,4,ext)
    rows=[]
    for batch in ([65536] if arm=='dense' else [16384,65536]):
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        e=(HostAverageGameEngine if arm=='game' else LargeChoiceEngine)(tree,d,t,net=net,graph=True)
        e.leaf_rows=batch;x=d.new_full((1,len(d)),1/len(d));e.compile(x,x);e.advance(2);torch.cuda.synchronize()
        begin=time.perf_counter();e.advance(updates);torch.cuda.synchronize()
        row=dict(arm=arm,leaf_rows=batch,seconds_per_update=(time.perf_counter()-begin)/updates,compile_and_run_seconds=time.perf_counter()-start,
            peak_gib=torch.cuda.max_memory_allocated()/2**30,edges=tree.e,nodes=tree.n,updates=updates)
        rows.append(row);atomic(OUT/f'final_checks/large_{arm}.json',dict(passed=True,rows=rows));event(stage='final_large_benchmark',**row)
        e.close();del e;clean()

@torch.no_grad()
def persistence():
    from scripts.pbs_final_build import engine_state,checkpoint,restore_file,restore_engine,release,distributions
    from scripts.pbs_large_growth import transfer_large
    from scripts.pbs_deviation_allocation import choose_expansions
    from scripts.pbs_final_study import decide
    import shutil
    d,t,c,net,_=load('game',128);x=d.new_full((1,len(d)),1/len(d))
    tree=LargeTree(t.shape[-1],57,0,d.device,2,[]);ident=dict(test='final_restart_v1')
    e=HostAverageGameEngine(tree,d,t,net=net,graph=True);e.compile(x,x);e.advance(24)
    state=engine_state(e,ident,[],0,0,[]);path=OUT/'final_checks/restart.pt.zst';assert checkpoint(path,state)
    del state;e.advance(32);torch.cuda.synchronize();expected=[z.cpu() for z in e.average()];leaves=[[z.clone() for z in p] for p in e.host_sums]
    e.close();del e;clean()
    state=restore_file(path,ident);e=HostAverageGameEngine(tree,d,t,net=net,graph=True);e.compile(x,x);restore_engine(e,state);del state
    e.advance(32);torch.cuda.synchronize()
    restart_error=max(float((a-b.cpu()).abs().max()) for a,b in zip(expected,e.average()))
    for a,b in zip(expected,e.average()):torch.testing.assert_close(a,b.cpu(),atol=2e-6,rtol=2e-5)
    for aa,bb in zip(leaves,e.host_sums):
        for a,b in zip(aa,bb):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    old=release(e,True);scores=distributions(e,True);new,cost,detail=choose_expansions(tree,scores,2000)
    del e;clean();bigger=LargeTree(t.shape[-1],57,0,d.device,2,new)
    e=HostAverageGameEngine(bigger,d,t,net=net,graph=True);e.compile(x,x);transfer_large(old,e);e.advance(16)
    assert torch.isfinite(e.reg[0]).all();e.close();del e,old,tree,bigger;clean()
    path.unlink();path.with_suffix('.json').unlink()
    cases=[(dict(paired_game_minus_dense=dict(mean_pp=1,ci95_pp=[.2,1.8]),panels={'N0':dict(ci95_pp=[.2,1.8])},validation_rmse={'game':.1,'dense':.12}),'game'),
           (dict(paired_game_minus_dense=dict(mean_pp=-1,ci95_pp=[-1.8,-.2]),panels={'N0':dict(ci95_pp=[-1.8,-.2])},validation_rmse={'game':.1,'dense':.12}),'dense'),
           (dict(paired_game_minus_dense=dict(mean_pp=.1,ci95_pp=[-1,1.2]),panels={'N0':dict(ci95_pp=[-1,1.2])},validation_rmse={'game':.1,'dense':.12}),'game')]
    for case,answer in cases:assert decide(case)[0]==answer
    atomic(OUT/'final_checks/persistence.json',dict(passed=True,restart_max_policy_error=restart_error,growth_added=cost,selection_cases=len(cases)))
    event(stage='final_persistence_checks_passed',growth_added=cost)

@torch.no_grad()
def full_export():
    import shutil
    from scripts.pbs_final_build import release,distributions
    d,t,c,net,_=load('game',128);ext=read(OUT/'final_topology.json')['extensions']
    tree=LargeTree(t.shape[-1],-1,0,d.device,4,ext);x=d.new_full((1,len(d)),1/len(d))
    e=HostAverageGameEngine(tree,d,t,net=net,graph=True);e.leaf_rows=16384;e.compile(x,x);e.advance(32)
    start=time.perf_counter();old=release(e,True);scores=distributions(e,True)
    assert scores.shape==(3,len(tree.boundary)) and bool((scores>=0).all())
    del old,scores;clean()
    plan=export_game_engine(e,0,dict(smoke=True));folder=OUT/'final_checks/large_export'
    receipt=save_plan(folder,plan,dict(smoke='full3m_game'))
    result=dict(passed=True,edges=tree.e,seconds=time.perf_counter()-start,
        compressed_gib=sum(v['compressed_bytes'] for v in receipt['arrays'].values())/2**30,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,receipt=receipt)
    atomic(OUT/'final_checks/export.json',result);event(stage='final_export_passed',**{k:v for k,v in result.items() if k!='receipt'})
    # This newly-created validation artifact is scratch, not an experiment policy.
    del e,tree,plan;clean();shutil.rmtree(folder)

@torch.no_grad()
def handoffs():
    from scripts.pbs_final_evaluate import players
    from scripts.run_pbs_continuation_policy import folder_for
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs55_runtime import Opponent55
    import numpy as np
    reports=[]
    for arm in ('dense','game'):
        folder=folder_for(arm,128)/'opening';ident=read(folder/'complete.json')['identity']
        d,t,net,ps=players(arm,128,folder,ident)
        for seat,p in enumerate(ps):
            plan=p.opening.plan
            hs=[h for h,n in plan.index.items() if int(plan.degrees[n])==0 and h and h.bit_length()<t.shape[-1]-13 and h.bit_count()%2==seat]
            if not hs:hs=[h|(1<<h.bit_length()) for h,n in plan.index.items() if h and int(plan.degrees[n])==0 and h.bit_length()<t.shape[-1]-14 and (h.bit_count()+1)%2==seat]
            hist=min(hs,key=lambda z:(z.bit_length(),z));before=time.perf_counter();prob=p.tensor_probabilities([hist],seat)
            torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob.sum(-1)),atol=3e-6,rtol=3e-5)
            assert torch.isfinite(prob).all() and prob.min()>=0
            assert (prob[:,:,1:hist.bit_length()+1]==0).all()
            old=p.solves;torch.testing.assert_close(p.tensor_probabilities([hist],seat),prob,atol=0,rtol=0);assert p.solves==old
            for n in (0,1,2):
                a=MinRaiseD1(p,n,base=StableActualD1(p));pair=[a,a];pair[seat]=p
                rr=play(d,t,pair,np.random.default_rng(271126+seat+n*100))
                assert np.isfinite(rr['score'])
            h=Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy');pair=[h,h];pair[seat]=p
            rr=play(d,t,pair,np.random.default_rng(271126+seat))
            reports.append(dict(arm=arm,seat=seat,history=str(hist),seconds=time.perf_counter()-before,solves=p.solves))
            event(stage='final_handoff_passed',**reports[-1])
        del ps,p,net;clean()
    atomic(OUT/'final_checks/handoffs.json',dict(passed=True,reports=reports))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--large',choices=['dense','game']);p.add_argument('--updates',type=int,default=16)
    p.add_argument('--persistence',action='store_true');p.add_argument('--export',action='store_true');p.add_argument('--handoffs',action='store_true');a=p.parse_args()
    if a.large:large(a.large,a.updates)
    elif a.persistence:persistence()
    elif a.export:full_export()
    elif a.handoffs:handoffs()
    else:small()
