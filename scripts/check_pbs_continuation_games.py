"""GPU arithmetic, export and full-size efficiency checks before production."""
import argparse
import time
import traceback
from scripts.pbs_continuation_study import OUT,LAB,setup,atomic,event,clean
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine,export_game_engine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_sog import Solution
from scripts.pbs_sog_committed import CommittedPlan,save_plan,load_plan
from scripts.collect_pbs_continuation_games import root_inspection

@torch.no_grad()
def checks():
    d,t,c,original=setup();torch.manual_seed(26112623)
    base=(original.call_utility+original.correction).clamp(-1,1)
    noise=.08*(1-base.abs())[:,None,None]*torch.randn(len(base),2,2,len(d),len(d),device=d.device).tanh()
    net=ContinuationGameBank(d,t,(base[:,None,None]+noise).clamp(-1,1))
    result=[]
    tree=LargeTree(t.shape[-1],57,0,d.device,2,[])
    x=d.new_full((2,len(d)),1/len(d))
    e=LargeChoiceEngine(tree,d,t,2,net=original,graph=True);e.compile(x,x);e.advance(32)
    p,r,v,br=e.inspect();vv,gg=root_inspection(e,x,x)
    for seat in (0,1):torch.testing.assert_close(vv[seat],v[seat][:,0]/(x@d),atol=2e-6,rtol=2e-5)
    e.close();del e,tree,p,r,v,br,vv,gg;clean()
    for actor in (0,1):
        tree=LargeTree(t.shape[-1],57,actor,d.device,2,[])
        x=torch.rand(3,len(d),device=d.device);y=torch.rand_like(x)
        x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        profiles=[]
        for fused,graph in [(False,False),(True,False),(True,True)]:
            e=ContinuationGameEngine(tree,d,t,len(x),net=net,graph=graph)
            e.fused_responses=fused;e.compile(x,y);e.advance(256)
            p,r,v,br=e.inspect();mass=[y@d.T,x@d];joint=(x*mass[0]).sum(1)
            zero=sum((v[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
            assert float(zero.abs().max())<3e-5
            for s in (0,1):assert bool((br[s][:,0]+1e-7>=v[s][:,0]).all())
            profiles.append(dict(value=[v[s][:,0].clone()/mass[s] for s in (0,1)],br=[br[s][:,0].clone()/mass[s] for s in (0,1)],policy=[z.clone() for z in p]))
            if fused and graph:
                q=Solution(e,(1<<57)|(1<<3) if actor==0 else 1<<57,None)
                q.metrics={}
                expected=CommittedPlan.from_solution(q)
                actual=export_game_engine(e,q.history,{})
                for a,b in zip(expected.bounds,actual.bounds):torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-4)
                for a,b in zip(expected.p,actual.p):torch.testing.assert_close(a,b,atol=0,rtol=0)
                folder=OUT/f'checks/plan_actor{actor}'
                save_plan(folder,actual,dict(check=True,actor=actor))
                loaded=load_plan(folder,dict(check=True,actor=actor))
                for a,b in zip(actual.bounds,loaded.bounds):torch.testing.assert_close(a,b,atol=0,rtol=0)
                del q,expected,actual,loaded
            e.close();del e,p,r,v,br;clean()
        errors=[]
        for profile in profiles[1:]:
            for key in ('value','br'):
                for a,b in zip(profiles[0][key],profile[key]):
                    torch.testing.assert_close(a,b,atol=5e-5,rtol=5e-4)
                    errors.append(float((a-b).abs().max()))
        result.append(dict(actor=actor,max_normalized_value_error=max(errors)))
        event(stage='correctness',**result[-1]);del tree,profiles;clean()
    atomic(OUT/'checks.json',dict(passed=True,checks=result))

@torch.no_grad()
def benchmark():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    net=ContinuationGameBank(d,t,base[:,None,None].expand(-1,2,2,-1,-1).contiguous())
    timings=[]
    for arm,rows in [('dense',16384)]+[('game',n) for n in (8192,16384,32768,65536)]:
        torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        tree=LargeTree(t.shape[-1],-1,0,d.device,4,[])
        e=(LargeChoiceEngine if arm=='dense' else ContinuationGameEngine)(tree,d,t,net=original if arm=='dense' else net,graph=True)
        e.leaf_rows=rows;x=d.new_full((1,len(d)),1/len(d));e.compile(x,x)
        torch.cuda.synchronize();compile_seconds=time.perf_counter()-began
        e.advance(8);torch.cuda.synchronize();start=time.perf_counter();e.advance(64);torch.cuda.synchronize()
        row=dict(arm=arm,leaf_rows=rows,seconds_per_update=(time.perf_counter()-start)/64,
                 compile_seconds=compile_seconds,peak_gib=torch.cuda.max_memory_allocated()/2**30,edges=tree.e,
                 boundary_claims=tree.lasts[tree.boundary].unique().cpu().tolist())
        timings.append(row);atomic(OUT/'benchmark.json',dict(opening=timings));event(stage='opening_benchmark',**row)
        e.close();del e,tree;clean()

def main():
    p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    if a.benchmark:benchmark()
    else:checks()

if __name__=='__main__':
    try:main()
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
