"""Finite GPU-A validation/tuning; never starts a learner or changes GPU B."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, fcntl, gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_representation import RepresentationValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine, BroadSearch
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.run_pbs30 import atomic_json


def sync(): torch.cuda.synchronize()


@torch.no_grad()
def main(a):
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    print('Waiting for the existing GPU-A learner to finish its PAUSE boundary.',flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs55_representation_learning_20261110/PAUSE').exists()
    torch.set_num_threads(1);torch.manual_seed(8111101)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    d,t,c=game55('cuda'); net=RepresentationValue(d,t,c,kind='augmented_density',baseline='call').eval()
    rows=[]
    def log(**kw):
        kw['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        print(json.dumps(kw),flush=True)
        with (out/f'{a.stage}.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')
        atomic_json(out/'status.json',kw)
    def save():atomic_json(out/f'{a.stage}.json',dict(stage=a.stage,results=rows))
    def ranges(n):
        x=torch.rand(n,len(d),device=d.device);y=torch.rand_like(x)
        x[x<.3]=0;y[y<.3]=0
        return x/x.sum(1,keepdim=True),y/y.sum(1,keepdim=True)
    def release():gc.collect();torch.cuda.empty_cache()
    if a.stage=='gates':
        net.trunk[-1].weight.normal_(0,.01)
        for actor in (0,1):
            x,y=ranges(3);tree=SharedMassTree(d,t,62,actor,depth=2,shared_calls=True)
            ref=RepresentationEngine(tree,net,3,graph=False,refresh=4).run(x,y,24,trace=True)
            engine=BroadAvgEngine(tree,net,3,refresh=4)
            got=engine.run(x,y,24,trace=True)
            error=float((ref['trace']-got['trace'].flatten(0,1)).abs().max())
            value_error=max(float((u-v).abs().max()) for u,v in zip(ref['values'],got['values']))
            rows.append(dict(check='specialized_two_ply',actor=actor,max_policy_error=error,max_value_error=value_error));log(**rows[-1])
            for u,v in zip(ref['values'],got['values']):torch.testing.assert_close(u,v,atol=1e-4,rtol=.001)
            del ref,got,engine;release()
            for last,depth in ((56,3),(60,4),(65,4)):
                tree=SharedMassTree(d,t,last,actor,depth=depth,shared_calls=True)
                eager=BroadAvgEngine(tree,net,3,refresh=4)
                graph=BroadAvgEngine(tree,net,3,refresh=4,graph=True)
                draws=torch.tensor([3,13,24],device=d.device)
                # Traced eager execution vs mixed eager sample + captured steps.
                ref=eager.run(x,y,24,draws,trace=True)
                got=graph.run(x,y,24,draws)
                error=float((ref['sampled_policy']-got['sampled_policy']).abs().max())
                torch.testing.assert_close(ref['sampled_policy'],got['sampled_policy'],atol=.001,rtol=.003)
                for p,q in zip(ref['values'],got['values']):torch.testing.assert_close(p,q,atol=2e-5,rtol=.001)
                average=tree.normalize_strategy(eager.sums[0]);rr=tree.reaches(average,x,y)
                expected=tree.leaves(rr,net) if len(tree.boundary) else None
                vv,_=tree.backup(average,rr,leaf_values=expected)
                for seat,mass in enumerate((y@d.T,x@d)):
                    torch.testing.assert_close(ref['values'][seat],vv[seat][:,0]/mass.clamp_min(1e-30),atol=3e-5,rtol=.001)
                from scripts.pbs_broad_collection import advance
                # Ensure actual nonterminal handoffs, rather than vacuously
                # passing because a late learned policy always calls.
                xx=x.repeat_interleave(16,0);yy=y.repeat_interleave(16,0)
                bp=(.95*ref['belief_policy']+.05*tree.uniform).repeat_interleave(16,0)
                play=tree.normalize_strategy((tree.column>0)[None,:,None].to(d.dtype).expand(len(xx),-1,len(d)))
                torch.manual_seed(212);child=advance(tree,play,xx,yy,bp)
                br=tree.reaches(bp,xx,yy)
                if len(tree.boundary):assert len(child['last'])>0
                from scripts.pbs18_value_v2 import valid_range
                for seat,key in ((0,'x'),(1,'y')):
                    torch.testing.assert_close(child[key],valid_range(br[seat][child['indices'],child['nodes']]),atol=2e-7,rtol=1e-5)
                assert bool((child['actor']==(actor+tree.depth)%2).all())
                rows.append(dict(check='graph_reference_handoff',actor=actor,last=last,depth=depth,max_policy_error=error,survivors=len(child['last'])))
                log(**rows[-1]);del eager,graph,ref,got;release()
        save();return
    torch.set_float32_matmul_precision('high')
    if a.stage=='sweep':
        for last,depth in ((48,3),(55,3),(60,4)):
            tree=SharedMassTree(d,t,last,0,depth=depth,shared_calls=True)
            for n in ((128,256,512,1024) if a.high_only else (1,4,16,32,64,128)):
                for graph in ((False,True) if n in (1,16) else (True,)):
                    engine=None
                    try:
                        x,y=ranges(n);release();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                        engine=BroadAvgEngine(tree,net,n,refresh=4,graph=graph,chunk=a.chunk)
                        engine.run(x,y,4,values=False);sync();setup=time.perf_counter()-start
                        times=[]
                        for _ in range(2):
                            begin=time.perf_counter();engine.run(x,y,32);sync();times.append(time.perf_counter()-begin)
                        sec=min(times);peak=torch.cuda.max_memory_allocated()/2**30
                        row=dict(last=last,depth=depth,batch=n,graph=graph,seconds32=sec,roots_per_second=n/sec,
                                 projected512_seconds=sec*16,setup_seconds=setup,peak_gib=peak,chunk=a.chunk)
                    except torch.cuda.OutOfMemoryError:
                        row=dict(last=last,depth=depth,batch=n,graph=graph,error='out_of_memory');peak=99
                    rows.append(row);log(**row);save();del engine;release()
                    if peak>25:break
                if peak>25:break
        return
    if a.stage=='opening':
        # Streaming callback intentionally retains no huge profiles.
        x=d.new_full((1,len(d)),1/len(d));tree=SharedMassTree(d,t,-1,0,depth=4,shared_calls=True)
        for chunk in (4096,16384,32768):
            release();torch.cuda.reset_peak_memory_stats();engine=BroadAvgEngine(tree,net,1,chunk=chunk)
            begin=time.perf_counter();engine.run(x,x,a.updates,observer=lambda *args:None,log=log);sync()
            sec=time.perf_counter()-begin;row=dict(chunk=chunk,updates=a.updates,seconds=sec,
                projected512_seconds=sec*512/a.updates,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                nodes=tree.n,edges=tree.e,neural_leaves=len(tree.boundary))
            rows.append(row);log(**row);save();del engine;release()
        return
    from scripts.pbs_broad_collection import collect
    from scripts.pbs_broad_eval import evaluate_broad
    search=BroadSearch(d,t,net,refresh=4,batches=(8,16,128),deep_batches={3:a.batch,4:2*a.batch},
                       opening_updates=a.updates,deep_updates=a.updates,chunk=a.chunk,adaptive=True)
    if a.stage=='collect':
        data,stats=collect(search,a.episodes,a.shallow_updates,log,opening_updates=a.updates)
        assert all(bool(torch.isfinite(data[k]).all()) for k in ('x','y','v0','v1'))
        rows.append(stats);save();torch.save({k:v.cpu() for k,v in data.items()},out/'collection_smoke.pt')
    elif a.stage=='eval':
        result=evaluate_broad(search,Opponent55(),a.episodes,log,updates=a.updates,controls=False)
        rows.append(result);save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_broad_validation_20261111')
    p.add_argument('--stage',choices=['gates','sweep','opening','collect','eval'],required=True)
    p.add_argument('--updates',type=int,default=32);p.add_argument('--episodes',type=int,default=32)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--chunk',type=int,default=8192)
    p.add_argument('--high-only',action='store_true')
    p.add_argument('--shallow-updates',type=int,default=1024)
    main(p.parse_args())
