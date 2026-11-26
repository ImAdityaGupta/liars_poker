"""Finite 50/25/25 grow/solve/export smoke at the proposed opening scale."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,time
from pathlib import Path
import numpy as np
import torch
from scripts.run_pbs_five_search import setup,clean,transfer_fast,checkpoint_save,checkpoint_load,restore_checkpoint
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_growth import transfer_large,restore_large
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_choice_export import release_for_selection,frontier_distributions_bounded,export_large_engine
from scripts.pbs_deviation_allocation import choose_expansions
from scripts.pbs_sog_committed import save_plan,load_plan
from scripts.control_pbs_leaf_study import atomic,utc
OUT=Path(__file__).resolve().parents[1]/'artifacts/pbs_sog_learning_lab_20261121/large_solver_20261125'

@torch.no_grad()
def main(a):
    torch.set_num_threads(4);d,t,c,net=setup();x=d.new_full((1,len(d)),1/len(d))
    torch.backends.cuda.matmul.allow_tf32=False
    extension=[];used=0;previous=None;stages=[];start=time.perf_counter()
    folder=OUT/a.name;folder.mkdir(parents=True,exist_ok=True)
    for stage in range(a.stages+1):
        began=time.perf_counter();tree=(LargeTree if a.fast_tree else GSGTree)(t.shape[-1],-1,0,'cuda',4,extension)
        e=LargeChoiceEngine(tree,d,t,net=net,graph=a.graph)
        e.leaf_rows=a.leaf_rows;e.tensor_matmul=a.tensor_matmul
        e.compile(x,x)
        if previous is not None:
            (transfer_large if a.fast_tree else transfer_fast)(previous,e)
            del previous;previous=None;gc.collect()
        torch.cuda.synchronize();setup_seconds=time.perf_counter()-began
        began=time.perf_counter();e.advance(a.selection_updates if stage<a.stages else a.updates)
        torch.cuda.synchronize();solve_seconds=time.perf_counter()-began
        row=dict(stage=stage,edges=tree.e,setup_seconds=setup_seconds,solve_seconds=solve_seconds,
                 peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if stage<a.stages:
            began=time.perf_counter();previous=release_for_selection(e)
            scores=frontier_distributions_bounded(e)
            extra,cost,detail=choose_expansions(tree,scores,a.extra*(stage+1)//a.stages-used)
            extension+=extra;used+=cost
            row.update(selection_seconds=time.perf_counter()-began,added=cost,
                       edges_by_bucket=detail['edges_by_bucket'],selected=detail['selected'])
            del e,tree,scores;clean()
        else:
            row['final_updates']=a.updates
        stages.append(row);atomic(folder/'status.json',dict(utc=utc(),stages=stages))
        atomic(folder/'topology.json',dict(extensions=[str(x) for x in extension],used=used,stage=stage))
        print(json.dumps(row),flush=True)
    ident=dict(smoke=a.name,extra=a.extra,stages=a.stages)
    # Verify real resumable state by replaying one update, restoring, and
    # reproducing it. Save only a compact root projection for comparison.
    cp=folder/'checkpoint.pt.zst'
    before=time.perf_counter();checkpoint_save(cp,e,extension,a.stages,used,stages,ident)
    e.advance(1);root=e.p[0][0,:t.shape[-1]].clone();regroot=e.reg[0][0,:t.shape[-1]].clone()
    restored=checkpoint_load(cp,ident);assert restored is not None
    restore_large(e,restored);del restored;e.advance(1)
    torch.testing.assert_close(e.p[0][0,:t.shape[-1]],root,rtol=2e-5,atol=5e-7)
    torch.testing.assert_close(e.reg[0][0,:t.shape[-1]],regroot,rtol=1e-6,atol=1e-7)
    checkpoint_seconds=time.perf_counter()-before
    before=time.perf_counter();plan=export_large_engine(e,0,dict(updates=a.updates+1,seconds=solve_seconds))
    export_seconds=time.perf_counter()-before;del e;clean()
    receipt=save_plan(folder/'plan',plan,ident)
    loaded=load_plan(folder/'plan',ident)
    for field in ('p','bounds'):
        for aa,bb in zip(getattr(plan,field),getattr(loaded,field)):
            torch.testing.assert_close(aa,bb,rtol=0,atol=0)
    result=dict(utc=utc(),passed=True,stages=stages,elapsed=time.perf_counter()-start,
        checkpoint_seconds=checkpoint_seconds,export_seconds=export_seconds,
        plan_bytes=sum(v['compressed_bytes'] for v in receipt['arrays'].values()),
        checkpoint_bytes=cp.stat().st_size)
    atomic(folder/'result.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='growth_smoke')
    p.add_argument('--extra',type=int,default=2097152);p.add_argument('--stages',type=int,default=2)
    p.add_argument('--selection-updates',type=int,default=4);p.add_argument('--updates',type=int,default=16)
    p.add_argument('--leaf-rows',type=int,default=65536);p.add_argument('--graph',action='store_true')
    p.add_argument('--tensor-matmul',action='store_true')
    p.add_argument('--fast-tree',action='store_true');main(p.parse_args())
