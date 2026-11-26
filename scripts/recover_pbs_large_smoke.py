"""Complete the saved full-size smoke without repeating any growth work."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,time
import torch
from scripts.benchmark_pbs_large_choice import OUT
from scripts.run_pbs_five_search import setup,clean,checkpoint_load
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_growth import restore_large
from scripts.pbs_large_choice_export import export_large_engine
from scripts.pbs_sog_committed import save_plan,load_plan
from scripts.control_pbs_leaf_study import atomic,utc

@torch.no_grad()
def main():
    began=time.perf_counter();torch.set_num_threads(4)
    folder=OUT/'growth_fast16';cp=folder/'checkpoint.pt.zst'
    ident=json.loads(cp.with_suffix('.json').read_text())['identity']
    state=checkpoint_load(cp,ident);assert state is not None
    d,t,c,net=setup();x=d.new_full((1,len(d)),1/len(d))
    torch.backends.cuda.matmul.allow_tf32=False
    tree=LargeTree(t.shape[-1],-1,0,'cuda',4,state['extensions'])
    e=LargeChoiceEngine(tree,d,t,net=net,graph=True);e.leaf_rows=65536
    e.compile(x,x);restore_large(e,state);e.advance(1)
    rows=[z[0,:t.shape[-1]].clone() for z in e.p]
    restore_large(e,state);e.advance(1)
    differences=[float((z[0,:t.shape[-1]]-r).abs().max()) for z,r in zip(e.p,rows)]
    for z,r in zip(e.p,rows):torch.testing.assert_close(z[0,:t.shape[-1]],r,rtol=2e-5,atol=5e-7)
    stages=state['stages'];updates=state['counter']+1;del state
    recovered=time.perf_counter()-began
    print(json.dumps(dict(stage='restored',seconds=recovered,max_difference=differences)),flush=True)
    start=time.perf_counter();plan=export_large_engine(e,0,dict(updates=updates,smoke_only=True))
    export_seconds=time.perf_counter()-start;del e;clean()
    receipt=save_plan(folder/'plan',plan,ident)
    loaded=load_plan(folder/'plan',ident)
    for field in ('p','bounds'):
        for a,b in zip(getattr(plan,field),getattr(loaded,field)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    result=dict(utc=utc(),passed=True,resumed_from_checkpoint=True,stages=stages,
        checkpoint_recovery_seconds=recovered,recovery_replay_max_difference=differences,
        export_seconds=export_seconds,recovery_and_export_seconds=time.perf_counter()-began,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        plan_bytes=sum(v['compressed_bytes'] for v in receipt['arrays'].values()),checkpoint_bytes=cp.stat().st_size)
    atomic(folder/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='stages'}),flush=True)

if __name__=='__main__':main()
