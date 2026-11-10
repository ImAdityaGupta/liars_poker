"""Algebra and streaming checks, followed optionally by a real 5v5 GPU timing."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs_deep_opening import OpeningEngine
from scripts.pbs30_runtime import Search
from scripts.pbs69_claim_order_eval import evaluate_claim_order


def check():
    torch.set_num_threads(1);torch.manual_seed(847)
    d,t,c=game18();d=d.double();t=t.double()
    # Nonzero nonlinear leaf values expose reach/sign errors as well as CALLs.
    def model(last,x,y,actor):
        x=x/x.sum(-1,keepdim=True).clamp_min(1e-30)
        y=y/y.sum(-1,keepdim=True).clamp_min(1e-30)
        return (.15*torch.sin(x*3+last[:,None]),-.13*torch.cos(y*2+last[:,None]))
    for depth in (2,4):
        a=Tree(d,t,8,0,depth=depth);b=Tree(d,t,8,0,depth=depth,shared_calls=True)
        a.uniform=a.uniform.double();b.uniform=b.uniform.double()
        p=a.normalize_strategy(torch.rand((2,a.e,a.h),dtype=torch.float64))
        x=torch.rand((2,a.h),dtype=torch.float64);y=torch.rand_like(x)
        va,qa=a.backup(p,a.reaches(p,x,y),model=model)
        vb,qb=b.backup(p,b.reaches(p,x,y),model=model)
        for left,right in zip(va+qa,vb+qb):torch.testing.assert_close(left,right,atol=1e-13,rtol=1e-12)
        ea=OpeningEngine(a,model);eb=OpeningEngine(b,model)
        for _ in range(8):ea.step();eb.step()
        torch.testing.assert_close(ea.p,eb.p,atol=1e-10,rtol=1e-10)
    class Fixed:
        tag='uniform'
        def tensor_probabilities(self,histories,actor):
            ps=torch.zeros((len(histories),len(d),19),dtype=d.dtype)
            for i,hist in enumerate(histories):
                last=int(hist).bit_length()-1
                if last>=0:ps[i,:,0]=1
                ps[i,:,last+2:]=1
            return ps/ps.sum(-1,keepdim=True)
    # Production uses float32; this comparison also exercises that exact path.
    d=d.float();t=t.float()
    search=Search(d,t,model,canonical_batch=1,graph=False)
    kw=dict(games=8,log=lambda **kw:None,updates=6,seed=391,controls=False)
    old=evaluate_claim_order(search,Fixed(),**kw)
    streamed=evaluate_claim_order(search,Fixed(),stream_root=True,cohort_size=4,**kw)
    import numpy as np
    np.testing.assert_allclose(old['scores'],streamed['scores'],atol=2e-5,rtol=2e-5)
    deep=evaluate_claim_order(search,Fixed(),stream_root=True,opening_depth=4,cohort_size=4,**kw)
    assert deep['complete']
    print(json.dumps(dict(checks='passed',checks_count=6)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--updates',type=int,default=3)
    p.add_argument('--checkpoint',default='artifacts/pbs55_20261105/main/round0029.pt')
    a=p.parse_args();check()
    if a.gpu:
        from scripts.pbs55_runtime import game55,new_model
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=new_model(d,t,c);z=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        net.load_state_dict(z['model']);net.chunk=32768
        tree=Tree(d,t,-1,0,depth=4,shared_calls=True)
        print(json.dumps(dict(nodes=tree.n,edges=tree.e,leaves=len(tree.boundary))),flush=True)
        engine=OpeningEngine(tree,net);times=[]
        for i in range(a.updates):
            torch.cuda.synchronize();start=time.perf_counter();engine.step();torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            print(json.dumps(dict(update=i+1,seconds=times[-1],peak_gib=torch.cuda.max_memory_allocated()/2**30,
                allocated_gib=torch.cuda.memory_allocated()/2**30)),flush=True)
        print(json.dumps(dict(projected_opening_minutes=times[-1]*512/60)),flush=True)
