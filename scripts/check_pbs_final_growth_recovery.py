"""Validate the failed final transition against its actual saved state."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import time
import shutil
import torch
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,event,clean,sha
from scripts.pbs_final_study import FINAL,identity
from scripts.pbs_final_build import restore_file
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_final_engine import HostAverageGameEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_growth import transfer_large
from scripts.pbs_continuation_game_engine import export_game_engine
from scripts.pbs_sog_committed import save_plan
from scripts.run_pbs_large_overnight import opening_telemetry

@torch.no_grad()
def main():
    ident=identity();checkpoint=FINAL/'construction.pt.zst';original_sha=sha(checkpoint)
    state=restore_file(checkpoint,ident)
    assert state['growth_only'] and state['stage']==16 and state['used']==2097152
    d,t,c,net,_=load('game',512);x=d.new_full((1,len(d)),1/len(d))
    tree=LargeTree(t.shape[-1],-1,0,d.device,4,state['extensions'])
    e=HostAverageGameEngine(tree,d,t,net=net,graph=True);e.leaf_rows=16384;e.compile(x,x)
    before=time.perf_counter();transfer_large(state['old'],e);torch.cuda.synchronize()
    transfer_seconds=time.perf_counter()-before
    # Verify every retained regret row, without another large GPU allocation.
    checked=0
    for seat in (0,1):
        old=state['old'];ot=old.tree;nt=e.tree
        old_nodes=ot.decision_nodes[seat].tolist();new_nodes=nt.decision_nodes[seat].cpu().tolist()
        local=nt.local.cpu();offsets=nt.offsets.cpu();degrees=nt.degrees.cpu()
        bymask={ot.masks[n]:n for n in old_nodes}
        for start in range(0,len(new_nodes),2048):
            src=[];dst=[]
            for n in new_nodes[start:start+2048]:
                oldn=bymask.get(nt.masks[n])
                if oldn is None:continue
                a=int(ot.local[ot.offsets[oldn]]);b=int(local[offsets[n]])
                degree=int(ot.degrees[oldn]);assert degree==int(degrees[n])
                src.extend(range(a,a+degree));dst.extend(range(b,b+degree))
            # Chunk the independent verification too.
            for begin in range(0,len(src),2048):
                aa=old.reg[seat][:,src[begin:begin+2048]]
                bb=e.reg[seat][:,dst[begin:begin+2048]].cpu()
                assert torch.equal(aa,bb);checked+=len(src[begin:begin+2048])
    del state;clean();begin=time.perf_counter();e.advance(32);torch.cuda.synchronize()
    seconds_per_update=(time.perf_counter()-begin)/32
    telemetry=opening_telemetry(e)
    event(stage='final_recovery_advance_passed',edges=tree.e,transfer_seconds=transfer_seconds,
        checked_regret_edges=checked,seconds_per_update=seconds_per_update)
    plan=export_game_engine(e,0,dict(recovery_smoke=True));del e,tree;clean()
    folder=OUT/'final_checks/recovery_export';receipt=save_plan(folder,plan,dict(recovery_fixture=1))
    assert sha(checkpoint)==original_sha
    result=dict(passed=True,checkpoint_sha=original_sha,transfer_seconds=transfer_seconds,
        seconds_per_update=seconds_per_update,checked_regret_edges=checked,telemetry=telemetry,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        export_gib=sum(v['compressed_bytes'] for v in receipt['arrays'].values())/2**30,
        changed_code_sha=sha(ROOT/'scripts/pbs_large_growth.py'))
    atomic(OUT/'final_checks/growth_recovery.json',result)
    del plan;clean();shutil.rmtree(folder) # newly-created test scratch only
    event(stage='final_growth_recovery_passed',**{k:v for k,v in result.items() if k!='telemetry'})

if __name__=='__main__':main()
