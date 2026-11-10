"""Production512-update GPU parity/speed gate using saved PBS targets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import fcntl,json,time,sys,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs69_runtime import game69,new_model,EvaluationSearch
from scripts.pbs69_fast_eval import DispatchSearch
from scripts.run_pbs30 import atomic_json

@torch.no_grad()
def main():
    base=Path('artifacts/pbs69_20261105');out=base/'eval_optimization';out.mkdir(exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert (base/'main/PAUSE').exists()
        torch.set_num_threads(1);torch.manual_seed(918)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game69('cuda');net=new_model(d,t,c);net.chunk=65536
        net.load_state_dict(torch.load(base/'main/round0003.pt',map_location='cpu',weights_only=False)['model']);net.eval()
        data=torch.load(base/'main/targets0003.pt',map_location='cuda',weights_only=False)
        records=[]
        for last,n in [(5,1),(30,8),(10,48)]:
            ix=(data['last']==last).nonzero().flatten()
            assert len(ix)
            ix=ix[torch.arange(n,device='cuda')%len(ix)]
            x,y=data['x'][ix],data['y'][ix]
            draws=torch.multinomial(torch.arange(1,513,device='cuda').float(),n,replacement=True)
            draws+=1
            reference=None
            for mode in ('reference','sorted'):
                search=EvaluationSearch(d,t,net,canonical_batch=16) if mode=='reference' else DispatchSearch(d,t,net,canonical_batch=16,adaptive=mode=='adaptive')
                torch.cuda.synchronize();start=time.perf_counter()
                result=search.solve(last,0,x,y,512,draws,values=False,dedup=False)['sampled_policy']
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                if reference is None:reference=result.clone()
                diff=(result-reference).abs();tree=search.tree(last,0)
                reaches=tree.reaches(reference,x,y)
                w0=reaches[0]*(reaches[1]@d.T)
                w1=reaches[1]*(reaches[0]@d)
                mass=(x*(y@d.T)).sum(1)
                weights=torch.where(tree.actors[tree.parent][None,:,None]==0,w0[:,tree.parent],w1[:,tree.parent])
                tv=(diff*weights).sum((1,2))/(2*mass.clamp_min(1e-30))
                r=dict(last=last,rows=n,mode=mode,seconds=elapsed,max_abs=float(diff.max()),
                       weighted_tv_mean=float(tv.mean()),weighted_tv_max=float(tv.max()),bitwise=bool(torch.equal(result,reference)))
                records.append(r);print(json.dumps(r),flush=True)
                atomic_json(out/'dispatch_sampling.json',dict(records=records,complete=False))
                search.clear();del search,result;gc.collect();torch.cuda.empty_cache()
        atomic_json(out/'dispatch_sampling.json',dict(records=records,complete=True,
            sorted_passed=all(r['bitwise'] for r in records if r['mode']=='sorted'),
            adaptive_passed=any(r['mode']=='adaptive' for r in records) and all(r['weighted_tv_max']<1e-5 for r in records if r['mode']=='adaptive')))

if __name__=='__main__':main()
