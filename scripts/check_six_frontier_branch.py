"""Retain all solver state while changing only the frozen continuation bank."""
from types import SimpleNamespace
import copy,time,gc,json
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.check_pbs_checkpoint_cycle import setup,expansions,state,compare
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_direct_checkpoint import DirectCheckpoint,numerical_layout
from scripts.export_six_frontier_policy import export
from scripts.pbs_checkpoint_policy import CheckpointOpening

@torch.no_grad()
def main():
    args=SimpleNamespace(full=False);old=setup(args);growth=expansions(old,args)
    old.grow(growth);old.advance(3);old.start_online_average(chunk=4096,max_gib=1);old.advance(3)
    folder=OUT/f'branch_check_{time.time_ns()}';folder.mkdir(parents=True)
    old.frozen_environment=folder/'old_environment.pt'
    torch.save(dict(d=old.d.cpu(),truth=old.truth.cpu(),experts=old.net.experts.cpu()),old.frozen_environment)
    old.checkpoint_growth=[dict(iteration=0,expansions=growth)]
    writer=DirectCheckpoint(folder/'restart',identity={'check':'branch'});writer.start(old,asynchronous=False)
    before=state(old,False);experts=(old.net.experts*.8+.05).clamp(-1,1)
    net=ContinuationGameBank(old.d,old.truth,experts)
    x,y=old.roots
    new=StreamingOpening(old.d,old.truth,net,x,y,target_nodes=180,max_batch=3,
        precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,early_average=True,
        raw_children=True,raw_child_limit=2**30,fast_storage=True,fast_children=True,fast_readonly=True,
        fast_paths=True,child_pages=True,resident_averages=True,fused_pack=True,fast_cf=True,
        global_children=True,stable_children=True,merge_children=True,fast_calls=True,lazy_arena=True)
    new.codec.pool.max_bytes=4*2**30;new.average_max_gib=1
    assert numerical_layout(old)==numerical_layout(new)
    receipt=writer.restore(new);error=compare(state(new,False),before)
    torch.testing.assert_close(new.net.experts,experts,rtol=0,atol=0)
    new.checkpoint_growth=copy.deepcopy(old.checkpoint_growth)
    new.frozen_environment=folder/'new_environment.pt'
    torch.save(dict(d=new.d.cpu(),truth=new.truth.cpu(),experts=experts.cpu()),new.frozen_environment)
    old.release_gpu();del old;gc.collect();torch.cuda.empty_cache()
    new.advance(2);assert new.iteration==8 and new.online_average.count==5 and new.online_average.start==3
    result=export(new,folder/'policy',{'check':'branch'})
    policy=CheckpointOpening.load(folder/'policy')
    torch.testing.assert_close(policy.experts,experts.cpu(),rtol=0,atol=0)
    for h in range(1<<new.truth.shape[-1]):
        if policy.covers(h):
            p=policy.rows(h);assert torch.isfinite(p).all() and (p>=0).all()
            torch.testing.assert_close(p.sum(1),torch.ones(len(p)),rtol=1e-5,atol=1e-6)
    atomic(OUT/'branch_check.json',dict(passed=True,restore_error=error,source_iteration=6,
        final_iteration=8,average_start=3,average_count=5,matrix_changed=True,restore=receipt,policy=result))
    print((OUT/'branch_check.json').read_text())

if __name__=='__main__':main()
