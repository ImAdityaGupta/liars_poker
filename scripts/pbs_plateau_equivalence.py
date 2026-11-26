"""Short float64 equivalence gate for specialized and generic CFR-AVG paths."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_target_budget_diagnostic import solve_summary
from scripts.pbs_plateau_depth import StableEngine,StableCompact
from scripts.pbs_plateau_diagnostics import write_json


def suppress_roundoff_ties(broad, compact, tolerance):
    """Diagnostic only: ignore near-zero cumulative regrets relative to root CF mass.

    This is deliberately NOT a proposed production cutoff: very small genuine
    regrets at rare histories also need to be preserved in a production design.
    It tests whether floating-point ties explain a failed implementation gate.
    """
    tree=broad.tree
    original_tree_normalize=tree.normalize_strategy
    def generic(q):
        if q.data_ptr()==broad.reg.data_ptr():
            mass0=broad.y@tree.d.T;mass1=broad.x@tree.d
            scale=torch.where(broad.actor_mask,mass0[:,None],mass1[:,None])
            q=torch.where(q <= tolerance*(broad.counter+1)*scale,0.,q)
        return original_tree_normalize(q)
    tree.normalize_strategy=generic
    original_compact_normalize=compact.normalize
    def specialized(reg,legal,uniform,axis):
        seat=compact.a if axis==1 else compact.b
        mass=compact.y@tree.d.T if seat==0 else compact.x@tree.d
        scale=mass.reshape((len(mass),)+(1,)*(reg.ndim-2)+(tree.h,))
        reg=torch.where(reg <= tolerance*(compact.counter+1)*scale,0.,reg)
        return original_compact_normalize(reg,legal,uniform,axis)
    compact.normalize=specialized


@torch.no_grad()
def main(a):
    out=Path(a.out)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    package=torch.load(out/'panel.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda')
    net=make_model(d,t,c,package['model_config'],package['model']).double().eval()
    d,t=d.double(),t.double();data=package['data'];results=[];started=time.perf_counter()
    ix=package['groups'][5]['rows'][0]
    for actor in (0,1):
        x,y=data['x'][ix:ix+1].cuda().double(),data['y'][ix:ix+1].cuda().double()
        if actor:x,y=y,x
        last=int(data['last'][ix]);tree=SharedMassTree(d,t,last,actor,depth=2,shared_calls=True)
        # Tree constructs a float32 uniform table; use exact double normalisation in this gate.
        tree.uniform=(1/tree.degrees.double()[tree.parent])[None,:,None].expand(1,-1,len(d))
        for updates in (1,8,32):
            broad=StableEngine(tree,net,1,refresh=1,graph=False)
            compact=StableCompact(tree,net,1,refresh=1,graph=False)
            one=solve_summary(broad,x,y,updates,True)
            two=solve_summary(compact,x,y,updates,False)
            record=dict(actor=actor,last=last,updates=updates,
                value_max_error=float((one['values']-two['values']).abs().max()),
                policy_max_error=float((one['policy']-two['policy']).abs().max()))
            results.append(record);print(json.dumps(record),flush=True)
    passed=all(r['value_max_error']<1e-7 and r['policy_max_error']<1e-5 for r in results)
    traces=[]
    x,y=data['x'][ix:ix+1].cuda().double(),data['y'][ix:ix+1].cuda().double()
    tree=SharedMassTree(d,t,last,0,depth=2,shared_calls=True)
    tree.uniform=(1/tree.degrees.double()[tree.parent])[None,:,None].expand(1,-1,len(d))
    broad=StableEngine(tree,net,1,refresh=1,graph=False)
    compact=StableCompact(tree,net,1,refresh=1,graph=False)
    broad.reset(x,y);compact.x.copy_(x);compact.y.copy_(y);compact.reset()
    for it in range(1,9):
        broad.step();compact.step()
        cp=compact.pack(compact.p0,compact.p1)
        cr=compact.pack(compact.reg0,compact.reg1)
        dif=(cp-broad.p).abs()[0];flat=int(dif.argmax());edge,hand=divmod(flat,len(d))
        parent=int(tree.parent[edge]);siblings=(tree.parent==parent).nonzero().flatten()
        rec=dict(update=it,max_policy_error=float(dif.max()),parent=parent,hand=hand,
                 parent_actor=int(tree.actors[parent]),x=float(x[0,hand]),y=float(y[0,hand]),
                 broad_regrets=broad.reg[0,siblings,hand].tolist(),compact_regrets=cr[0,siblings,hand].tolist(),
                 broad_policy=broad.p[0,siblings,hand].tolist(),compact_policy=cp[0,siblings,hand].tolist())
        traces.append(rec)
        print(json.dumps({k:v for k,v in rec.items() if not isinstance(v,list)}),flush=True)
    tie_results=[]
    for actor in (0,1):
        x,y=data['x'][ix:ix+1].cuda().double(),data['y'][ix:ix+1].cuda().double()
        if actor:x,y=y,x
        for tolerance in (1e-14,1e-12):
            tree=SharedMassTree(d,t,last,actor,depth=2,shared_calls=True)
            tree.uniform=(1/tree.degrees.double()[tree.parent])[None,:,None].expand(1,-1,len(d))
            broad=StableEngine(tree,net,1,refresh=1,graph=False)
            compact=StableCompact(tree,net,1,refresh=1,graph=False)
            suppress_roundoff_ties(broad,compact,tolerance)
            one=solve_summary(broad,x,y,32,True);two=solve_summary(compact,x,y,32,False)
            rec=dict(actor=actor,tolerance=tolerance,updates=32,
                value_max_error=float((one['values']-two['values']).abs().max()),
                policy_max_error=float((one['policy']-two['policy']).abs().max()))
            tie_results.append(rec);print(json.dumps(rec),flush=True)
    write_json(out/'equivalence.json',dict(results=results,passed=passed,seconds=time.perf_counter()-started,
        traces=traces,
        tie_results=tie_results,
        caveat='Short float64 eager-path comparison on one sparse PBS in both actor orientations; not a long-solve stability guarantee.'))
    print(json.dumps(dict(passed=passed,seconds=time.perf_counter()-started)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
