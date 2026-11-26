"""Finite current-backup GPU gates and isolated batch sweep."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_current_half_learning import CurrentHalfSearch,CurrentHalfEngine,CurrentHalfBroadEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json

def setup(out):
    assert torch.cuda.is_available(),'No CPU fallback'
    torch.set_grad_enabled(False);torch.set_num_threads(1);torch.manual_seed(161659)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    state=torch.load(out/'smoke/checkpoint.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(state['model'],strict=False)
    # A tiny smoke may reject its fit on held-out histories. Still exercise
    # genuinely nonzero neural residuals in all numerical and throughput gates.
    if not bool(net.trunk[-1].weight.abs().max()>0):
        net.trunk[-1].weight.normal_(0,.002)
        net.trunk[-1].bias.normal_(0,.002)
    return d,t,net

def case(a):
    out=Path(a.out);d,t,net=setup(out);last,n=a.case
    s=CurrentHalfSearch(d,t,net,refresh=4);tree=s.tree(last,0)
    x=torch.rand(n,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=x.roll(1,1)
    torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
    e=CurrentHalfEngine(tree,net,n,refresh=4,share_graph_pool=True) if tree.depth==2 else s._engine(last,0,n)
    e.run(x,y,4);torch.cuda.synchronize();setup_s=time.perf_counter()-begin
    begin=time.perf_counter();r=e.run(x,y,32);torch.cuda.synchronize();elapsed=time.perf_counter()-begin
    assert all(torch.isfinite(v).all() and v.abs().max()<1.002 for v in r['values'])
    z=dict(last=last,depth=tree.depth,batch=n,seconds=elapsed,setup_seconds=setup_s,
           pbs_updates_per_second=n*32/elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(out/f'batch_{last}_{n}.json',z);print(json.dumps(z),flush=True)

def main(a):
    out=Path(a.out);d,t,net=setup(out);checks=[]
    def progress(**kw):
        atomic_json(out/'gate_progress.json',dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    for depth,last in ((2,35),(4,49)):
        progress(kind='numerical_parity',depth=depth,last=last)
        tree=SharedMassTree(d,t,last,0,depth=depth,shared_calls=True)
        x=torch.rand(2,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=x.roll(1,1)
        p=tree.normalize_strategy(torch.rand(2,tree.e,len(d),device=d.device))
        reference,_=tree.backup(p,tree.reaches(p,x,y),model=net)
        if depth==2:
            e=CurrentHalfEngine(tree,net,2,graph=False,refresh=1);e.x.copy_(x);e.y.copy_(y);e.reset()
            aa,bb=e.unpack(p);e.p0.copy_(aa);e.p1.copy_(bb);_,_,got=e.backup()
        else:
            e=CurrentHalfBroadEngine(tree,net,2,graph=False,refresh=1);e.reset(x,y)
            reach=tree.reaches(p,x,y);leaves=tree.leaves(reach,e)
            got=tuple(e.backup_seat(p,reach,seat,leaves[seat])[0][:,0] for seat in (0,1))
        masses=(y@d.T,x@d);error=max(float(((got[s]-reference[s][:,0])/masses[s]).abs().max()) for s in (0,1))
        assert error<2e-5,('direct backup',depth,error)
        del e,reference,p,got;gc.collect();torch.cuda.empty_cache()
        results=[];updates=512 if depth==2 else 64
        for graph in (False,True):
            e=(CurrentHalfEngine(tree,net,2,graph=graph,refresh=4,share_graph_pool=True) if depth==2 else
               CurrentHalfBroadEngine(tree,net,2,graph=graph,refresh=4,stable_numerics=True))
            r=e.run(x,y,updates)
            results.append({k:r[k].cpu() for k in ('sampled_policy','belief_policy')})
            del e,r;gc.collect();torch.cuda.empty_cache()
        diff=max(float((results[0][k]-results[1][k]).abs().max()) for k in results[0])
        assert diff<2e-5,('graph parity',depth,diff)
        checks.append(dict(depth=depth,updates=updates,direct_normalized_error=error,graph_max_error=diff))
        print(json.dumps(checks[-1]),flush=True)
    atomic_json(out/'numerical_gate.json',dict(passed=True,checks=checks))
    del d,t,net;gc.collect();torch.cuda.empty_cache()
    rows=[];chosen={}
    for last in (20,36,49):
        available=[];declines=0;best=0.
        for n in (1,4,16,32,64,128):
            progress(kind='batch_sweep',last=last,batch=n,completed=len(rows))
            path=out/f'batch_{last}_{n}.json'
            with (out/f'batch_{last}_{n}.log').open('w') as f:
                try:code=subprocess.run([sys.executable,'-u',__file__,'--out',str(out),'--case',str(last),str(n)],stdout=f,stderr=subprocess.STDOUT,timeout=240).returncode
                except subprocess.TimeoutExpired:code='timeout'
            if code:
                detail=(out/f'batch_{last}_{n}.log').read_text()
                if 'out of memory' in detail.lower() or code=='timeout':break
                raise RuntimeError(detail[-3000:])
            z=json.loads(path.read_text());rows.append(z);available.append(z)
            rate=z['pbs_updates_per_second'];declines=declines+1 if rate<.85*best else 0;best=max(best,rate)
            print(json.dumps(z),flush=True)
            if z['peak_gib']>24 or declines>=2:break
        safe=[z for z in available if z['peak_gib']<24] or available[:1]
        peak=max(z['pbs_updates_per_second'] for z in safe)
        winner=min((z for z in safe if z['pbs_updates_per_second']>=.95*peak),key=lambda z:z['batch'])
        chosen[f'{winner["depth"]}:{last}']=winner['batch']
        atomic_json(out/'batch_tuning.json',dict(results=rows,chosen=chosen))
    progress(kind='numerical_and_batch_checks_complete',completed=len(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--case',type=int,nargs=2);a=p.parse_args()
    case(a) if a.case else main(a)
