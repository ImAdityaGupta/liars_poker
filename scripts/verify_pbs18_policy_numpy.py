"""Independent CPU/FP64 full best responses for a saved PBS18 policy.

Uses conditional opponent chance distributions and ordinary handwise BR
backups, not Tree.backup/evaluate or CUDA kernels. No own-policy reach enters
the attacking player's dynamic program.
"""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree,game18


def independent_full_br(tree,policy,seat):
    p=np.asarray(policy,dtype=np.float64)
    d=tree.d.double().numpy();truth=tree.t.numpy()
    offsets=tree.offsets.numpy();degrees=tree.degrees.long().numpy()
    child=tree.child.numpy();actors=tree.actors.numpy();lasts=tree.lasts.numpy()
    prior=d.sum(1 if seat==0 else 0)
    conditional=(d/prior[:,None]) if seat==0 else (d.T/prior[:,None])
    reach=np.ones((tree.n,tree.h),dtype=np.float64)
    for node in range(tree.n):
        lo=int(offsets[node]);hi=lo+int(degrees[node]);edges=np.arange(lo,hi)
        raises=edges[child[edges]>=0]
        reach[child[raises]]=reach[node]*(p[raises] if actors[node]!=seat else 1)
    value=np.zeros_like(reach)
    payoff={}
    for last in range(tree.k):
        for actor in (0,1):
            u=(2*truth[:,:,last]-1)*(1 if actor==1 else -1)
            if seat==1:u=-u.T
            payoff[(last,actor)]=u*conditional
    for node in range(tree.n-1,-1,-1):
        lo=int(offsets[node]);hi=lo+int(degrees[node]);edges=np.arange(lo,hi)
        ch=child[edges];raise_mask=ch>=0
        q=np.empty((len(edges),tree.h),dtype=np.float64)
        q[raise_mask]=value[ch[raise_mask]]
        if not raise_mask.all():
            call_edge=edges[~raise_mask][0]
            r=reach[node]*(p[call_edge] if actors[node]!=seat else 1)
            q[~raise_mask]=payoff[(int(lasts[node]),int(actors[node]))]@r
        value[node]=q.max(0) if actors[node]==seat else q.sum(0)
    return float(prior@value[0])


def main(a):
    torch.set_num_threads(1);d,t,_=game18();tree=Tree(d,t,-1,0)
    data=torch.load(a.policy,map_location='cpu',weights_only=True);p=data['policy'][0].numpy()
    sums=np.add.reduceat(p,tree.offsets.numpy(),axis=0)
    print(json.dumps(dict(kind='policy_normalization',max_error=float(np.max(np.abs(sums-1))),
        min_probability=float(np.min(p)),bad_rows=int(np.sum(np.abs(sums-1)>1e-5)),
        nan=int(np.isnan(p).sum()))),flush=True)
    assert np.min(p)>=0 and np.isfinite(p).all()
    # Preserve the original file. Explicitly repair any under-normalized rows
    # before independent scoring, and report the score change against the original.
    p=p.astype(np.float64)/sums.astype(np.float64)[tree.parent.numpy()]
    started=time.perf_counter();br=[independent_full_br(tree,p,s) for s in (0,1)]
    result=dict(policy=a.policy,gap_percent=50*sum(br),p1_win=50*(1-br[1]),p2_win=50*(1-br[0]),
                seconds=time.perf_counter()-started,method='independent CPU NumPy FP64 full BR')
    for key in ('gap_percent','p1_win','p2_win'):
        result[key+'_difference']=result[key]-data['result'][key]
        assert abs(result[key+'_difference'])<.001,(key,result,data['result'])
    print(json.dumps(result),flush=True)
    Path(a.out).write_text(json.dumps(result,indent=2))
    torch.save(dict(policy=torch.from_numpy(p).float()[None],result=result,
                    source=a.policy,normalization='FP64 per-infoset sum'),Path(a.out).with_suffix('.pt'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--policy',required=True);ap.add_argument('--out',required=True)
    main(ap.parse_args())
