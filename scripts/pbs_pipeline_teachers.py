"""Bounded stratified reanalysis of saved PBSs, with explicit teacher provenance."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_leaf_refresh import RefreshSearch
from scripts.pbs_compact_runtime import SharedMassTree,SharedCompactEngine
from scripts.pbs55_query_learning import FIELDS,subset
from scripts.pbs_pipeline_research import ResearchValue
from scripts.run_pbs30 import save,atomic_json


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**kw):
        event=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(551109)
        d,t,c=game55('cuda');z=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        replay=z['replay']['data'];net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(z['model'])
        # Fixed public buckets, both sources and old/new label cohorts. Held out from fitting.
        candidates=[];groups=[]
        for last in (6,14,22,30,38,46,54,60,64):
            rows=[]
            for source in (0,1):
                for recent in (False,True):
                    mask=(replay['last']==last)&replay['validation']&(replay['source']==source)
                    mask&=(replay['birth']>=35) if recent else (replay['birth']<35)
                    ids=mask.nonzero().flatten();rows.extend(ids[torch.randperm(len(ids))[:2]].tolist())
            if rows:
                begin=len(candidates);candidates+=rows;groups.append((last,begin,len(candidates)))
        ids=torch.tensor(candidates);data=subset({k:replay[k] for k in FIELDS},ids)
        assert bool((data['actor']==0).all()), 'This stratification assumes the saved two-action block roots.'
        save(out/'selected.pt',dict(data=data,replay_ids=ids,birth=replay['birth'][ids],source=replay['source'][ids]))
        log(kind='selection',rows=len(ids),groups=groups)
        results=[];start=time.perf_counter()
        with torch.no_grad():
            for last,begin,end in groups:
                x,y=data['x'][begin:end].to(d.device),data['y'][begin:end].to(d.device)
                w=hand_weights(d,x,y);pred=net(data['last'][begin:end].to(d.device),x,y,0)
                values={'old':tuple(data[f'v{s}'][begin:end].to(d.device) for s in (0,1)), 'network':pred}
                for refresh,updates in ((4,1024),(4,4096),(1,1024)):
                    path=out/f'teacher_{last}_r{refresh}_u{updates}.pt';began=time.perf_counter()
                    if path.exists():v=torch.load(path,map_location=d.device,weights_only=False)['values']
                    else:
                        search=RefreshSearch(d,t,net,refresh=refresh,batches=(8,8,8),adaptive=True)
                        log(kind='teacher_start',last=last,refresh=refresh,updates=updates,rows=len(x))
                        r=search.solve(last,0,x,y,updates,values=True);v=r['values'];search.clear()
                        save(path,dict(values=tuple(q.cpu() for q in v),seconds=time.perf_counter()-began,
                            reference='fresh round43',last=last,refresh=refresh,updates=updates,replay_ids=ids[begin:end]))
                        del search,r;gc.collect();torch.cuda.empty_cache()
                    name=f'r{refresh}_u{updates}';values[name]=v
                    row=dict(last=last,teacher=name,rows=len(x),seconds=time.perf_counter()-began)
                    row['comparisons']={key:[float(((v[s]-vv[s]).square()*w[s]).sum(1).mean().sqrt()) for s in (0,1)]
                        for key,vv in values.items() if key!=name}
                    results.append(row);atomic_json(out/'results.json',results);log(kind='teacher_complete',**row)
                if last>=30 and time.perf_counter()-start<a.minutes*60:
                    depth=4 if last>=54 else 3
                    count=4096 if depth==68-last else 512
                    path=out/f'teacher_{last}_d{depth}_u{count}.pt';began=time.perf_counter()
                    # Two roots per public bucket to bound expanded-tree cost.
                    if path.exists():v=torch.load(path,map_location=d.device,weights_only=False)['values']
                    else:
                        tree=SharedMassTree(d,t,last,0,depth=depth,shared_calls=True)
                        log(kind='deep_start',last=last,depth=depth,updates=count,rows=2,nodes=tree.n)
                        engine=SharedCompactEngine(tree,net,min(2,len(x)),True,graph=True)
                        r=engine.run(x[:2],y[:2],count);v=r['values']
                        save(path,dict(values=tuple(q.cpu() for q in v),last=last,depth=depth,updates=count,
                            reference='fresh round43',replay_ids=ids[begin:end][:2],seconds=time.perf_counter()-began))
                        del engine,tree,r;gc.collect();torch.cuda.empty_cache()
                    row=dict(last=last,teacher=f'd{depth}_u{count}',rows=len(v[0]),seconds=time.perf_counter()-began,
                        comparisons={key:[float(((v[s]-vv[s][:len(v[0])]).square()*w[s][:len(v[0])]).sum(1).mean().sqrt())
                            for s in (0,1)] for key,vv in values.items()})
                    results.append(row);atomic_json(out/'results.json',results);log(kind='deep_complete',**row)
                if time.perf_counter()-start>=a.minutes*60:break
        log(kind='complete',seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='artifacts/pbs55_fresh_data_20261108/checkpoint.pt')
    p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/teachers');p.add_argument('--minutes',type=float,default=20)
    main(p.parse_args())
