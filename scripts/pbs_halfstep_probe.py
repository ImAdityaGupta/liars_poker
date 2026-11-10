"""Small matched diagnostic of the currently uncaptured alternating half-step."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_pipeline_runtime import ResearchRefreshEngine,ResearchSearch,load_research_model
from scripts.pbs55_query_learning import frontier_queries
from scripts.pbs_halfstep_queries import halfstep_policies
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import save,atomic_json
from scripts.pbs_compact_runtime import SharedMassTree

class Probe(ResearchRefreshEngine):
    def __init__(self,*args,**kw):
        self.records=[];self.changes=[]
        self.generator=torch.Generator(device=args[0].device).manual_seed(911191)
        super().__init__(*args,**kw)
    def advance(self,iteration):
        if iteration in (129,513,1021):
            before=(self.p0,self.p1);after=halfstep_policies(self)
            x=self.x if self.a==0 else self.y;y=self.y if self.a==0 else self.x
            from scripts.pbs18_value_v2 import valid_range
            first=[valid_range(x[:,None]*p0[:,1:])[:,self.ni] for p0,p1 in (before,after)]
            second=[valid_range(y[:,None]*p1[:,self.ni,self.nj]) for p0,p1 in (before,after)]
            self.changes.append(dict(last=self.tree.last,actor=self.a,iteration=iteration,
                first_tv=float((first[0]-first[1]).abs().sum(-1).mean()/2),
                second_tv=float((second[0]-second[1]).abs().sum(-1).mean()/2)))
            rng=self.generator.get_state()
            for phase,policies in enumerate((before,after)):
                self.generator.set_state(rng)
                z=frontier_queries(self,len(self.x),self.generator,policies)
                z.update(phase=torch.full((len(z['last']),),phase),iteration=torch.full((len(z['last']),),iteration))
                self.records.append(z)
        super().advance(iteration)

@torch.no_grad()
def main():
    import fcntl
    out=Path('artifacts/pbs55_pipeline_20261109/halfsteps');out.mkdir(exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(991191)
        d,t,c=game55('cuda');net,_=load_research_model('artifacts/pbs55_pipeline_20261109/model_warm_all.pt',d,t,c)
        cp=torch.load('artifacts/pbs55_fresh_data_20261108/checkpoint.pt',map_location='cpu',weights_only=False)
        data=cp['replay']['data'];records=[];changes=[]
        for last in (8,30,52):
            ids=((data['last']==last)&data['validation']).nonzero().flatten();ids=ids[torch.randperm(len(ids))[:8]]
            x,y=data['x'][ids].to(d.device),data['y'][ids].to(d.device)
            tree=SharedMassTree(d,t,last,0,depth=2);engine=Probe(tree,net,len(x),refresh=4)
            engine.run(x,y,1024);records+=engine.records;changes+=engine.changes
            del engine,tree;gc.collect();torch.cuda.empty_cache()
        z={k:torch.cat([r[k] for r in records]) for k in records[0]};save(out/'queries.pt',z)
        x,y=z['x'].to(d.device),z['y'].to(d.device)
        pred=net(z['last'].to(d.device),x,y,0);w=hand_weights(d,x,y)
        v=[torch.empty_like(x),torch.empty_like(y)];search=ResearchSearch(d,t,net,refresh=4,batches=(8,16,64),adaptive=True)
        for last in sorted(z['last'].unique().tolist()):
            ids=(z['last']==last).nonzero().flatten().to(d.device);solved=search.solve(last,0,x[ids],y[ids],2048)
            for s in (0,1):v[s][ids]=solved['values'][s]
            print(json.dumps(dict(last=last,rows=len(ids))),flush=True)
        err=torch.stack([((pred[s]-v[s]).square()*w[s]).sum(1) for s in (0,1)],1).cpu()
        results=[]
        for phase in (0,1):
            for iteration in (129,513,1021):
                mask=(z['phase']==phase)&(z['iteration']==iteration)
                results.append(dict(phase=phase,iteration=iteration,rows=int(mask.sum()),rmse=err[mask].mean(0).sqrt().tolist()))
        save(out/'targets.pt',dict(values=tuple(q.cpu() for q in v),errors=err))
        atomic_json(out/'results.json',dict(results=results,changes=changes,
            note='Warm feature model; fresh2048-step local teachers; diagnostic, not exact truth or a policy comparison.'))
        search.clear()
main()
