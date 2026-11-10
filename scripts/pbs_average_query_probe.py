"""Test CFR-AVG's learnability motivation, without pretending to implement CFR-AVG.

At matched public leaves compare current-iterate and average-prefix PBSs against
fresh local search labels. Deployment and training policies are unchanged.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_internal_targets import AveragedBaseEngine
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_leaf_refresh import RefreshSearch
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json,save


class ProbeEngine(AveragedBaseEngine):
    def __init__(self,*args,**kw):
        self.records=[];self.generator=torch.Generator(device=args[0].device).manual_seed(331109)
        super().__init__(*args,**kw)
    def advance(self,iteration):
        super().advance(iteration)
        if iteration not in (128,512,1024):return
        b=len(self.x);h=self.h;n=len(self.ni);w=self.counter*(self.counter+1)/2
        current=(self.p0,self.p1);average=(self.sum0/w,self.sum1/w)
        # One uniform and one reached leaf per parent; exact same leaf for both PBSs.
        uniform=torch.randint(n,(b,1),device=self.tree.device,generator=self.generator)
        cx=self.x[:,None]*self.p0[:,1:][:,self.ni]
        cy=self.y[:,None]*self.p1[:,self.ni,self.nj]
        reach=(cx*(cy@self.tree.d.T)).sum(-1)
        safe=torch.where(reach.sum(1,keepdim=True)>0,reach,torch.ones_like(reach))
        reached=torch.multinomial(safe,1,generator=self.generator)
        indices=torch.cat((uniform,reached),1);rows=torch.arange(b,device=self.tree.device)[:,None]
        ii,jj=self.ni[indices],self.nj[indices]
        for kind,(p0,p1) in enumerate((current,average)):
            x=valid_range(self.x[:,None]*p0[rows,ii+1]);y=valid_range(self.y[:,None]*p1[rows,ii,jj])
            valid=(x.double()*(y.double()@self.tree.d.double().T)).sum(-1)>0
            self.records.append(dict(last=(jj+self.tree.last+1).cpu().flatten(),x=x.cpu().reshape(-1,h),y=y.cpu().reshape(-1,h),
                kind=torch.full((2*b,),kind),iteration=torch.full((2*b,),iteration),
                parent=torch.full((2*b,),self.tree.last),valid=valid.cpu().flatten(),
                sampling=torch.tensor([0,1]).repeat(b),pair=torch.arange(2*b)))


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
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(11009)
        d,t,c=game55('cuda');cp=torch.load('artifacts/pbs55_fresh_data_20261108/checkpoint.pt',map_location='cpu',weights_only=False)
        net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(cp['model']);data=cp['replay']['data'];records=[]
        for last in (8,30,52):
            ids=((data['last']==last)&data['validation']).nonzero().flatten();ids=ids[torch.randperm(len(ids))[:8]]
            x,y=data['x'][ids].to(d.device),data['y'][ids].to(d.device)
            tree=SharedMassTree(d,t,last,0,depth=2);engine=ProbeEngine(tree,net,len(x),refresh=4)
            engine.run(x,y,1024);records+=engine.records
            log(kind='parent_probed',last=last,rows=len(x),queries=sum(len(r['last']) for r in records))
            del engine,tree;gc.collect();torch.cuda.empty_cache()
        z={k:torch.cat([r[k] for r in records]) for k in records[0]}
        # Each current/average pair must have both well-defined compatible PBSs.
        groups={}
        for i in range(len(z['last'])):
            key=tuple(int(z[k][i]) for k in ('parent','iteration','pair'))
            groups.setdefault(key,[]).append(i)
        keep=[i for rows in groups.values() if len(rows)==2 and bool(z['valid'][rows].all()) for i in rows]
        z={k:v[keep] for k,v in z.items()};save(out/'queries.pt',z)
        x,y=z['x'].to(d.device),z['y'].to(d.device);last=z['last'].to(d.device)
        pred=net(last,x,y,0);weights=hand_weights(d,x,y);targets=[torch.zeros_like(x),torch.zeros_like(y)]
        search=RefreshSearch(d,t,net,refresh=4,batches=(8,8,8),adaptive=True)
        for claim in sorted(z['last'].unique().tolist()):
            ids=(z['last']==claim).nonzero().flatten().to(d.device)
            solved=search.solve(claim,0,x[ids],y[ids],2048)
            for s in (0,1):targets[s][ids]=solved['values'][s]
            log(kind='queries_labelled',last=claim,rows=len(ids))
        errors=torch.stack([((pred[s]-targets[s]).square()*weights[s]).sum(1) for s in (0,1)],1).cpu()
        support=torch.stack([(v>1e-6).sum(1) for v in (x,y)],1).cpu()
        result=[]
        for iteration in (128,512,1024):
            for kind in (0,1):
                mask=(z['iteration']==iteration)&(z['kind']==kind)
                result.append(dict(iteration=iteration,kind='current' if kind==0 else 'average',rows=int(mask.sum()),
                    rmse=errors[mask].mean(0).sqrt().tolist(),support=support[mask].float().mean(0).tolist()))
        save(out/'targets.pt',dict(values=tuple(v.cpu() for v in targets),errors=errors))
        atomic_json(out/'results.json',dict(results=result,note='Paired public leaves; labels are fresh 2048-update local searches with the same frozen round43 network. No CFR-AVG policy was deployed.'))
        search.clear();log(kind='complete',result=result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_pipeline_20261109/average_queries');main(p.parse_args())
