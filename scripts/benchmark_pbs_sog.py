"""Production GPU parity/timing gate. Never runs or changes old evaluations."""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import SOGEngine,SOGSearch

OUT=Path('artifacts/pbs_sog_20261120');OUT.mkdir(exist_ok=True,parents=True)

def log(**data):
    data['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    print(json.dumps(data),flush=True)
    with (OUT/'benchmarks.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')

@torch.no_grad()
def main(a):
    d,t,c=setup();prepare_legacy();agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net.eval();net.requires_grad_(False);del agent
    log(stage='network',type=type(net).__name__,parameters=sum(p.numel() for p in net.parameters()))
    results=[]
    for last in a.lasts:
        for batch in a.batches:
            for fused in (False,True) if a.compare_leaf else (True,):
                e=None
                try:
                    x=torch.rand(batch,len(d),device='cuda');x/=x.sum(1,keepdim=True)
                    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                    tree=GSGTree(t.shape[-1],last,0,'cuda',2)
                    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    e=SOGEngine(tree,d,t,batch,net=net,graph=True,refresh=a.refresh,
                        fused_leaf=fused,leaf_chunk=a.chunk)
                    e.compile(x,y);torch.cuda.synchronize();setup_s=time.perf_counter()-start
                    start=time.perf_counter();e.advance(a.updates);torch.cuda.synchronize();seconds=time.perf_counter()-start
                    p,reach,values,br=e.inspect();torch.cuda.synchronize()
                    assert all(bool(torch.isfinite(v).all()) for v in values+br)
                    row=dict(stage='timing',last=last,batch=batch,fused=fused,updates=a.updates,
                        refresh=a.refresh,chunk=a.chunk,edges=tree.e,seconds=seconds,
                        roots_per_second=batch/seconds,setup_seconds=setup_s,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    log(**row);results.append(row)
                    del p,reach,values,br
                except torch.cuda.OutOfMemoryError:
                    log(stage='oom',last=last,batch=batch,fused=fused)
                    break
                finally:
                    if e is not None:e.close()
                    del e;gc.collect();torch.cuda.empty_cache()
    (OUT/'benchmark_summary.json').write_text(json.dumps(results,indent=2))
    # Full grown solve and first re-solve with a real net, both seats.
    x=d.new_ones(1,len(d))/len(d);s=SOGSearch(d,t,net,updates=64,extra_edges=1024,passes=1,refresh=a.refresh)
    for seat in (0,1):
        q=s.solve(0,x,x);history=1 if seat==0 else 3
        summary=q.summary(history,seat)
        del q;gc.collect();torch.cuda.empty_cache()
        q=s.solve(history,x,x,summary=summary)
        next_history=history|(1<<history.bit_length())
        rows=q.rows(next_history)
        assert bool(torch.isfinite(rows).all());torch.testing.assert_close(rows.sum(-1),torch.ones_like(rows[:,:,0]))
        log(stage='handoff',seat=seat,history=history,**q.metrics)
        del q;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batches',nargs='+',type=int,default=[1,2,4,8,16,32]);p.add_argument('--lasts',nargs='+',type=int,default=[-1,20,40])
    p.add_argument('--updates',type=int,default=32);p.add_argument('--refresh',type=int,default=1)
    p.add_argument('--chunk',type=int,default=16384);p.add_argument('--compare-leaf',action='store_true')
    main(p.parse_args())
