"""Timing and value parity for combining nearby latest-claim teacher groups."""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from collections import defaultdict
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_sog_mixed_roots import MixedRootChoiceSearch,MixedRootChoiceEngine,matching_extensions
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'mixed_roots_status.json',v)
    with (OUT/'mixed_roots_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


@torch.no_grad()
def main():
    d,t,c=setup();state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    pool=torch.load(OUT/'matrix_cycles/queries_00.pt',map_location='cpu',weights_only=False)
    for lower in (4,20):
        groups=defaultdict(list)
        for r in pool:
            if r['actor']==0 and lower<=r['last']<lower+8:groups[r['last']].append(r)
        # Round-robin input selection ensures several last claims share a batch.
        rows=[v[i] for i in range(max(map(len,groups.values()))) for _,v in sorted(groups.items()) if i<len(v)]
        for wanted in ((16,32,64) if lower==4 else (32,)):
            bb=rows[:wanted]
            if len(bb)<wanted:continue
            lasts=[r['last'] for r in bb];start_last=min(lasts)
            x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            q=MixedRootChoiceSearch(d,t,net,actual_lasts=lasts,updates=16).solve(history_for(start_last,0),x,y)
            tree=q.e.tree;growth_seconds=time.perf_counter()-start;del q;gc.collect();torch.cuda.empty_cache()
            start=time.perf_counter();e=MixedRootChoiceEngine(tree,d,t,wanted,net=net,actual_lasts=lasts,graph=True)
            e.compile(x,y);e.advance(512);pp,rr,v,br=e.inspect();torch.cuda.synchronize()
            mixed_seconds=time.perf_counter()-start
            mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1)
            target=torch.cat([v[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)],1).cpu()
            gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
            peak=torch.cuda.max_memory_allocated()/2**30
            log(stage='mixed',lower=lower,batch=wanted,last_claims=sorted(set(lasts)),edges=tree.e,
                growth_seconds=growth_seconds,solve_seconds=mixed_seconds,gap=float(gap.mean()),peak_allocated_gib=peak)
            # The second batch changes both root legality and ranges while
            # retaining graph addresses. Reversing the data gives a known answer.
            reverse=torch.arange(wanted-1,-1,-1,device=d.device)
            e.set_roots(list(reversed(lasts)));e.configure(x[reverse],y[reverse])
            torch.cuda.synchronize();again=time.perf_counter();e.advance(512)
            pp2,rr2,v2,br2=e.inspect();torch.cuda.synchronize()
            reused_seconds=time.perf_counter()-again
            reversed_target=torch.cat([v2[s][:,0]/mass[s][reverse].clamp_min(1e-30) for s in (0,1)],1).cpu()
            torch.testing.assert_close(reversed_target,target.flip(0),rtol=2e-5,atol=2e-5)
            log(stage='reused_graph',lower=lower,batch=wanted,seconds=reused_seconds,
                initial_compile_and_solve_seconds=mixed_seconds,parity=True)
            del pp2,rr2,v2,br2,reversed_target,reverse
            e.close();del e,v,br,gap,pp,rr;gc.collect();torch.cuda.empty_cache()
            reference=torch.empty_like(target);start=time.perf_counter()
            for last in sorted(set(lasts)):
                ids=[i for i,c in enumerate(lasts) if c==last]
                tr=GSGTree(t.shape[-1],last,0,d.device,2,matching_extensions(tree,last))
                e=FastExplicitChoiceEngine(tr,d,t,len(ids),net=net,graph=True);e.compile(x[ids],y[ids]);e.advance(512)
                pp,rr,v,br=e.inspect()
                reference[ids]=torch.cat([v[s][:,0]/mass[s][ids].clamp_min(1e-30) for s in (0,1)],1).cpu()
                e.close();del e,tr,v,br,pp,rr;gc.collect();torch.cuda.empty_cache()
            seconds=time.perf_counter()-start;weights=torch.cat((x*mass[0],y*mass[1]),1)/joint[:,None]/2
            error=target-reference;rmse=float((error.square()*weights.cpu()).sum(1).mean().sqrt())
            log(stage='comparison',lower=lower,batch=wanted,groups=len(set(lasts)),mixed_seconds=mixed_seconds,
                separate_seconds=seconds,speedup=seconds/mixed_seconds,weighted_head_rmse=rmse,max_head_error=float(error.abs().max()))
            assert rmse<.005,'Teacher values changed materially; inspect numerical behavior before use'
            del x,y,tree,target,reference,mass,weights;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')


if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
