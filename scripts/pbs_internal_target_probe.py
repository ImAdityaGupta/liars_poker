"""Check whether cheap internal-node labels approximate fresh child solves."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_pipeline_runtime import load_research_model,ResearchSearch
from scripts.pbs_internal_targets import AveragedResearchEngine
from scripts.pbs_compact_runtime import SharedMassTree,SharedCompactEngine
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import save,atomic_json


@torch.no_grad()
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
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(991109)
        d,t,c=game55('cuda');net,_=load_research_model(a.model,d,t,c)
        cp=torch.load('artifacts/pbs55_fresh_data_20261108/checkpoint.pt',map_location='cpu',weights_only=False)
        data=cp['replay']['data'];children=[];timings=[];started=time.perf_counter()
        for last in (-1,8,22,38,52):
            if last<0:x=d.new_full((1,len(d)),1/len(d));y=x.clone()
            else:
                ids=((data['last']==last)&data['validation']).nonzero().flatten()
                ids=ids[torch.randperm(len(ids))[:2]];x,y=data['x'][ids].to(d.device),data['y'][ids].to(d.device)
            tree=SharedMassTree(d,t,last,0,depth=2)
            engine=AveragedResearchEngine(tree,net,len(x),refresh=4)
            begin=time.perf_counter();engine.run(x,y,1024);torch.cuda.synchronize();solve_s=time.perf_counter()-begin
            begin=time.perf_counter();targets=engine.child_targets();torch.cuda.synchronize();extract_s=time.perf_counter()-begin
            for b in range(len(x)):
                reach=targets['reach'][b].clone();reach[targets['last'][b]>=67]=0
                chosen=reach.topk(min(2,len(reach))).indices.tolist()
                other=((reach>1e-6)&(reach<reach[chosen].min())).nonzero().flatten()
                if len(other):chosen.append(int(other[torch.randint(len(other),(1,))]))
                for i in chosen:
                    if reach[i]<=1e-8:continue
                    children.append({k:targets[k][b,i].detach().cpu().clone() for k in ('last','actor','x','y','v0','v1','reach')})
            timings.append(dict(last=last,roots=len(x),solve_seconds=solve_s,extraction_seconds=extract_s))
            log(kind='internal_targets',**timings[-1],children=len(children))
            del engine,tree,targets;gc.collect();torch.cuda.empty_cache()
        z={k:torch.stack([r[k] for r in children]) for k in children[0]};save(out/'children.pt',z)
        results=[];labels=[]
        for last in z['last'].unique().tolist():
            ids=(z['last']==last).nonzero().flatten();x,y=z['x'][ids].to(d.device),z['y'][ids].to(d.device)
            actor=int(z['actor'][ids[0]]);w=hand_weights(d,x,y);prediction=net(z['last'][ids].to(d.device),x,y,actor)
            row=dict(last=last,actor=actor,rows=len(ids),mean_parent_reach=float(z['reach'][ids].mean()))
            for depth in (1,2):
                begin=time.perf_counter();tree=SharedMassTree(d,t,last,actor,depth=depth,shared_calls=True)
                if depth==1:
                    engine=SharedCompactEngine(tree,net,len(x),True,graph=True)
                    solved=engine.run(x,y,2048);v=solved['values'];del engine
                else:
                    search=ResearchSearch(d,t,net,refresh=4,batches=(8,8,8),adaptive=True)
                    solved=search.solve(last,actor,x,y,2048);v=solved['values'];search.clear();del search
                row[f'depth{depth}']=dict(seconds=time.perf_counter()-begin,
                    internal_rmse=[float(((v[s]-z[f'v{s}'][ids].to(d.device)).square()*w[s]).sum(1).mean().sqrt()) for s in (0,1)],
                    network_rmse=[float(((v[s]-prediction[s]).square()*w[s]).sum(1).mean().sqrt()) for s in (0,1)])
                labels.append(dict(ids=ids,depth=depth,values=tuple(q.cpu() for q in v)))
                del tree,solved;gc.collect();torch.cuda.empty_cache()
            results.append(row);atomic_json(out/'results.json',dict(results=results,timings=timings))
            log(kind='child_checked',**row)
        save(out/'child_teachers.pt',labels);log(kind='complete',seconds=time.perf_counter()-started)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='artifacts/pbs55_pipeline_20261109/model_cold_all_residual.pt')
    p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/internal_targets');main(p.parse_args())
