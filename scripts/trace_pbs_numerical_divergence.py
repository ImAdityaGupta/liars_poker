"""Locate the first large difference, without changing production arithmetic."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_cfr_avg_numerics import centered_advantages,tree_advantages


@torch.no_grad()
def main(a):
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    package=torch.load('artifacts/pbs_plateau_20261114/B/panel.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda');net=make_model(d,t,c,package['model_config'],package['model']).double().eval()
    d,t=d.double(),t.double();data=package['data'];ids=package['groups'][3]['rows'][:4]
    x,y=data['x'][ids].cuda().double(),data['y'][ids].cuda().double();last=int(data['last'][ids[0]])
    tree=SharedMassTree(d,t,last,0,depth=2,shared_calls=True)
    b=BroadAvgEngine(tree,net,len(ids),refresh=1,graph=False,stable_numerics=True)
    c=RepresentationEngine(tree,net,len(ids),refresh=1,graph=False,stable_numerics=True)
    b.reset(x,y);c.x.copy_(x);c.y.copy_(y);c.reset()
    bphase={};cphase={}
    backup=b.backup_seat;normal=tree.normalize_strategy
    def bbackup(p,reach,seat,leaves):
        v,q=backup(p,reach,seat,leaves)
        bphase[seat]=dict(q=q.clone(),before=p.clone(),adv=tree_advantages(tree,q,p).clone())
        return v,q
    def bnormal(q):
        p=normal(q)
        if q.data_ptr()==b.reg.data_ptr():bphase[b.phase].update(p=p.clone(),reg=q.clone())
        return p
    b.backup_seat=bbackup;tree.normalize_strategy=bnormal
    cbackup=c.backup;cnormal=c.normalize
    def cback(need=None):
        q0,q1,v=cbackup(need)
        qa=torch.zeros_like(c.p0) if q0 is None else q0
        qb=torch.zeros_like(c.p1) if q1 is None else q1
        cphase[c.phase]=dict(q=c.pack(qa,qb),before=c.pack(c.p0,c.p1))
        return q0,q1,v
    def cnorm(reg,legal,uniform,axis):
        p=cnormal(reg,legal,uniform,axis)
        p0,p1=(p,c.p1) if axis==1 else (c.p0,p)
        cphase[c.phase].update(p=c.pack(p0,p1),reg=c.pack(c.reg0,c.reg1))
        return p
    c.backup=cback;c.normalize=cnorm
    records=[];start=time.perf_counter()
    for it in range(1,65):
        b.step();c.step()
        stop=False
        for seat in (0,1):
            bb,cc=bphase[seat],cphase[seat];diff=(bb['p']-cc['p']).abs()
            maxdiff=float(diff.max())
            rec=dict(update=it,seat=seat,max_policy_error=maxdiff,
                before_error=float((bb['before']-cc['before']).abs().max()))
            if maxdiff>1e-5:
                row,edge,hand=[int(z) for z in torch.unravel_index(diff.argmax(),diff.shape)]
                parent=int(tree.parent[edge]);siblings=(tree.parent==parent).nonzero().flatten()
                rec.update(row=row,parent=parent,hand=hand,parent_actor=int(tree.actors[parent]),
                    x=float(x[row,hand]),y=float(y[row,hand]),
                    broad_q=bb['q'][row,siblings,hand].tolist(),compact_q=cc['q'][row,siblings,hand].tolist(),
                    broad_reg=bb['reg'][row,siblings,hand].tolist(),compact_reg=cc['reg'][row,siblings,hand].tolist(),
                    broad_p=bb['p'][row,siblings,hand].tolist(),compact_p=cc['p'][row,siblings,hand].tolist())
                stop=True
            records.append(rec)
        if stop:break
    result=dict(last=last,records=records,seconds=time.perf_counter()-start)
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
