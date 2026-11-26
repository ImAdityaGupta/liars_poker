"""Finite comparable GPU probes; no training/evaluation queue is resumed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
from pathlib import Path
import time
import torch
from scripts.run_pbs_five_search import setup, clean
from scripts.pbs_gsg_search import GSGTree, select_growth
from scripts.pbs_sog_committed import MemoryChoiceEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.control_pbs_leaf_study import atomic,utc

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/large_solver_20261125'

@torch.no_grad()
def main(a):
    torch.set_num_threads(4)
    d,t,c,net=setup()
    torch.backends.cuda.matmul.allow_tf32=False
    x=d.new_full((a.batch,len(d)),1/len(d));y=x.clone()
    tree_cls=LargeTree if a.fast_tree else GSGTree
    start=time.perf_counter();tree=tree_cls(t.shape[-1],a.last,a.actor,'cuda',a.depth)
    if a.extra:
        mass=d.new_ones((1,len(tree.boundary)))
        ext,used,_=select_growth(tree,mass,mass*0,a.extra,8,share=0.)
        del tree,mass;clean()
        tree=tree_cls(t.shape[-1],a.last,a.actor,'cuda',a.depth,ext)
    print(json.dumps(dict(stage='tree',edges=tree.e,nodes=tree.n,boundary=len(tree.boundary),
                         seconds=time.perf_counter()-start)),flush=True)
    cls=MemoryChoiceEngine if a.engine=='reference' else LargeChoiceEngine
    e=cls(tree,d,t,a.batch,net=net,graph=a.graph,protected=a.protected)
    if hasattr(e,'leaf_rows'):e.leaf_rows=a.leaf_rows
    if hasattr(e,'hand_tile'):e.hand_tile=a.hand_tile
    if hasattr(e,'tensor_matmul'):e.tensor_matmul=a.tensor_matmul
    if hasattr(e,'packed_payoffs'):e.packed_payoffs=a.packed
    optout=x.new_full(x.shape,.1) if a.protected is not None else None
    e.configure(x,y,optout)
    timings={}
    if a.profile:
        for name in ('reaches','leaves','backup','normalize'):
            fn=getattr(e,name)
            def wrapped(*args,_fn=fn,_name=name,**kw):
                torch.cuda.synchronize();began=time.perf_counter()
                result=_fn(*args,**kw);torch.cuda.synchronize()
                timings[_name]=timings.get(_name,0)+time.perf_counter()-began
                return result
            setattr(e,name,wrapped)
    for _ in range(a.warmup):e.advance(1)
    torch.cuda.synchronize()
    if a.graph:e.compile(x,y,optout)
    timings.clear()
    setup_peak=torch.cuda.max_memory_allocated()/2**30
    torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
    for i in range(a.updates):e.advance(1)
    torch.cuda.synchronize();elapsed=time.perf_counter()-began
    row=dict(utc=utc(),**vars(a),edges=tree.e,nodes=tree.n,boundary=len(tree.boundary),
             seconds=elapsed,seconds_per_update=elapsed/a.updates,
             peak_gib=max(setup_peak,torch.cuda.max_memory_allocated()/2**30),
             timed_loop_peak_gib=torch.cuda.max_memory_allocated()/2**30,
             allocated_gib=torch.cuda.memory_allocated()/2**30,
             reserved_gib=torch.cuda.memory_reserved()/2**30,
             timings=dict(timings),setup_seconds=time.perf_counter()-start-elapsed)
    row['fused_frontier']=bool(getattr(e,'fused_frontier',False))
    if hasattr(e,'backup_maps'):
        row['backup_padded_actions_before']=sum((1<<(degree-1).bit_length())*len(nodes)
            for nodes,parts,degree,buckets,rows in e.backup_maps)
        row['backup_padded_actions_after']=sum(width*len(subset)
            for nodes,parts,degree,buckets,rows in e.backup_maps for subset,indices,width in buckets)
    e.close()
    assert all(torch.isfinite(z).all() for z in e.p+e.reg+e.sums)
    row['root_policy']=e.average()[a.actor][0,:t.shape[-1]-a.last-1].cpu().tolist() if a.last==-1 else None
    if a.export:
        from scripts.pbs_large_choice_export import export_large_engine
        from scripts.pbs_sog_committed import save_plan,load_plan
        before=time.perf_counter()
        plan=export_large_engine(e,0,dict(updates=int(e.counter),seconds=elapsed))
        export_seconds=time.perf_counter()-before
        receipt=save_plan(OUT/(a.name+'_plan'),plan,dict(probe=a.name))
        restored=load_plan(OUT/(a.name+'_plan'),dict(probe=a.name))
        for field in ('p','bounds'):
            for aa,bb in zip(getattr(plan,field),getattr(restored,field)):
                torch.testing.assert_close(aa,bb,rtol=0,atol=0)
        row.update(export_seconds=export_seconds,export_roundtrip=True,
            export_peak_gib=torch.cuda.max_memory_allocated()/2**30,
            plan_bytes=sum(v['compressed_bytes'] for v in receipt['arrays'].values()))
    OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/(a.name+'.json'),row)
    print(json.dumps({k:v for k,v in row.items() if k!='root_policy'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--engine',choices=['reference','large'],default='large')
    p.add_argument('--name',default='probe');p.add_argument('--depth',type=int,default=4)
    p.add_argument('--last',type=int,default=-1);p.add_argument('--actor',type=int,default=0)
    p.add_argument('--extra',type=int,default=0);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--updates',type=int,default=8);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--leaf-rows',type=int,default=16384);p.add_argument('--graph',action='store_true')
    p.add_argument('--tensor-matmul',action='store_true')
    p.add_argument('--export',action='store_true')
    p.add_argument('--packed',action='store_true')
    p.add_argument('--fast-tree',action='store_true')
    p.add_argument('--hand-tile',type=int,default=32)
    p.add_argument('--protected',type=int,choices=[0,1])
    p.add_argument('--profile',action='store_true');main(p.parse_args())
