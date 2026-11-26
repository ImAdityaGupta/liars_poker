"""Finite production-budget gate, isolated from the continuing learner."""
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from types import SimpleNamespace
from scripts import run_pbs_sog as run
from scripts.pbs_sog import SOGEngine
from scripts.pbs_gsg_search import GSGTree

@torch.no_grad()
def main():
    run.OUT=Path('artifacts/pbs_sog_20261120/runtime_gate');run.OUT.mkdir(parents=True,exist_ok=True)
    d,t,c=run.setup();net=run.load_net(d,t,c);net.requires_grad_(False)
    # Same production model and identical dense/sparse beliefs, not just a toy net.
    for actor in (0,1):
        torch.manual_seed(90+actor)
        x=torch.rand(3,len(d),device=d.device);y=torch.rand_like(x)
        x[1,:200]=0;y[2,:210]=0;x/=x.sum(-1,keepdim=True);y/=y.sum(-1,keepdim=True)
        last=40;tr=GSGTree(t.shape[-1],last,actor,d.device,2);outputs=[]
        initial=[]
        for fused in (False,True):
            e=SOGEngine(tr,d,t,3,net=net,graph=False,fused_leaf=fused)
            e.configure(x,y)
            reach=e.reaches(e.p,x,y)
            initial.append([e.leaves(reach,seat).clone() for seat in (0,1)])
            e.advance(8)
            outputs.append([v.clone() for v in (*e.p,*e.reg)])
            e.close();del e;gc.collect();torch.cuda.empty_cache()
        for a,b in zip(*initial):torch.testing.assert_close(a,b,atol=1e-12,rtol=2e-5)
        run.log(stage='float32_parity',actor=actor,leaf_max_abs=max(float((a-b).abs().max()) for a,b in zip(*initial)),
            strategy_max_abs=max(float((a-b).abs().max()) for a,b in zip(outputs[0][:2],outputs[1][:2])),
            regret_max_abs=max(float((a-b).abs().max()) for a,b in zip(outputs[0][2:],outputs[1][2:])))
        del outputs
    # Regret matching is discontinuous at zero. Isolate roundoff from a changed
    # implementation using the same production network in float64 as well.
    d,t,net=d.double(),t.double(),net.double();outputs=[]
    tr=GSGTree(t.shape[-1],40,0,d.device,2);x=x.double();y=y.double()
    for fused in (False,True):
        e=SOGEngine(tr,d,t,3,net=net,graph=False,fused_leaf=fused)
        e.configure(x,y);e.advance(8);outputs.append([z.clone() for z in (*e.p,*e.reg)])
        e.close();del e;gc.collect();torch.cuda.empty_cache()
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-6)
    d,t,net=d.float(),t.float(),net.float();del outputs
    run.log(stage='production_model_parity_passed')
    if '--parity-only' in sys.argv:return
    h=run.Opponent55('artifacts/reference_hybrid152k/average_policy')
    a=SimpleNamespace(updates=512,opening_updates=4096,teacher_updates=512,
        selection_updates=16,passes=2,extra_edges=4096,refresh=1,chunk=16384,
        terminal_cutoff=10,eval_games=8,d1_games=8,seed=2026112101)
    s=run.search_for(a,d,t,net);x=d.new_ones(1,len(d))/len(d)
    opening=s.solve(0,x,x,updates=a.opening_updates)
    run.log(stage='production_opening',**opening.metrics)
    for tag in ('H152','D1'):
        run.evaluate(a,d,t,net,np.random.default_rng(77),-1,h,tag,shared=(s,opening))
    del opening;gc.collect();torch.cuda.empty_cache()
    # Teacher batching at the actual growing-tree and iteration settings.
    for batch in (16,32,64):
        x=torch.rand(batch,len(d),device=d.device);y=torch.rand_like(x)
        x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        torch.cuda.reset_peak_memory_stats();q=s.solve((1<<20)|1,x,y)
        run.log(stage='grown_teacher_timing',batch=batch,peak_gib=torch.cuda.max_memory_allocated()/2**30,**q.metrics)
        del q;gc.collect();torch.cuda.empty_cache()
    run.log(stage='runtime_gate_complete')

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        run.log(stage='failed',error=traceback.format_exc());raise
