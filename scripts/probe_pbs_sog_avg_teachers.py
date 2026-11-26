"""Fixed-tree diagnostic: current-belief CFR-D versus modified CFR-AVG.

Reuse the previously tested finite-difference implementation. This experiment
has no resolving gadget and does not change the playable SoG policy. Both
variants reset on the same topology and use the same frozen value model.
"""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog import SOGSearch,SOGEngine,BatchedSOGLeaf
from scripts.pbs_repair_search import RepairEngine
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

class AvgTeacherEngine(SOGEngine):
    def __init__(self,*args,**kw):
        assert kw.get('protected') is None,'This pilot has no gadget'
        super().__init__(*args,**kw)
        self.average_leaves=True;self.correcting=True
        self.phase1_sums=[torch.zeros_like(p) for p in self.p]
        self.previous=[self.d.new_zeros(self.batch,len(self.tree.boundary),h) for h in self.hands]
    def step(self,observer=None):return RepairEngine.step(self,observer)
    def inspect(self):
        prior=self.correcting;self.correcting=False
        try:return super().inspect()
        finally:self.correcting=prior

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'avg_teacher_status.json',v)
    with (OUT/'avg_teacher_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

@torch.no_grad()
def main():
    d,t,c=setup();rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    state=torch.load(OUT/'small_expanded_211101.pt',map_location='cpu',weights_only=False);net=model(d,t,c,state['arch'],state=state['model'])
    groups={}
    for r in rows:groups.setdefault((r['last'],r['actor']),[]).append(r)
    for key in [(20,0),(-1,0)]:
        if key[0]<0:x=y=d.new_full((1,len(d)),1/len(d))
        else:
            rr=groups[key][:8];x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        q=SOGSearch(d,t,net,updates=16).solve(history_for(*key),x,y);tree=q.e.tree;del q;gc.collect();torch.cuda.empty_cache()
        posterior=net.marginals(x,y);root_mass=(x*(y@d.T)).sum(1)
        budgets=(512,2048) if key[0]>=0 else (1024,4096)
        for name,cls in [('current',SOGEngine),('modified_avg',AvgTeacherEngine)]:
            e=cls(tree,d,t,len(x),net=net,graph=True);start=time.perf_counter();e.compile(x,y)
            prior=None
            for budget in budgets:
                e.advance(budget-int(e.counter));p,reach,v,br=e.inspect()
                values=torch.cat([v[s][:,0]/((y@d.T) if s==0 else (x@d)).clamp_min(1e-30) for s in (0,1)],1)
                weights=torch.cat(posterior,1)/2
                gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/root_mass
                log(stage='solve',algorithm=name,last=key[0],actor=key[1],batch=len(x),updates=budget,seconds=time.perf_counter()-start,
                    local_frozen_leaf_gap=float(gap.mean()),zero_sum_error=float((values*weights).sum(1).abs().mean()),
                    target_change=None if prior is None else float(((values-prior).square()*weights).sum(1).mean().sqrt()),edges=tree.e)
                prior=values.clone();del p,reach,v,br,values
            e.close();del e;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
