"""GPU numerical and failure gates for direct compressed-state checkpoints."""
import gc
import json
from pathlib import Path
import tempfile
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_direct_checkpoint import DirectCheckpoint
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_combinatorial_tree import CombinatorialTree


def compare(a,b):
    for name in ('reg','sums','p','value_sum'):
        for u,v in zip(getattr(a.top,name),getattr(b.top,name)):torch.testing.assert_close(u,v,atol=0,rtol=0)
    torch.testing.assert_close(a.early.host,b.early.host,atol=0,rtol=0)
    assert a.store.frames.keys()==b.store.frames.keys()
    for key,row in a.store.frames.items():
        for name,u in row.items():
            v=b.store.frames[key][name]
            assert (u is None)==(v is None)
            if u is not None:
                torch.testing.assert_close(u.scale,v.scale,atol=0,rtol=0)
                # nvCOMP headers/padding need not be byte-identical after a
                # new compression call. Compare the actual solver state.
                za=torch.empty(u.shape,device='cuda');zb=torch.empty_like(za)
                a.store.codec.load(u,za,name);b.store.codec.load(v,zb,name)
                torch.testing.assert_close(za,zb,atol=0,rtol=0)


@torch.no_grad()
def main():
    torch.manual_seed(301130);torch.set_num_threads(4);torch.set_float32_matmul_precision('highest')
    k,h=12,32;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=d.new_full((1,h),1/h);opts=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',
        host_mode='slab',prefetch=True,early_average=True,raw_children=True,raw_child_limit=2**30,
        fast_storage=True,fast_children=True,fast_readonly=True,fast_paths=True,child_pages=True,
        resident_averages=True,fused_pack=True,fast_cf=True,global_children=True,stable_children=True,merge_children=True)
    folder=Path(tempfile.mkdtemp(prefix='direct_checkpoint_gate_',dir=OUT));identity=dict(test='direct_checkpoint_v1')
    writer=UpperTrace(folder,identity,create=True)
    a=StreamingOpening(d,t,net,x,x,trace_writer=writer,**opts)
    for stage in range(2):
        a.advance(4);items=[]
        for pi,p in enumerate(a.plans[:3]):
            tr=CombinatorialTree(k,p['second'],0,'cpu',4);leaf=stage;node=int(tr.boundary[leaf])
            history=p['histories'][0]|(tr.masks[node]<<(p['second']+1))
            items.append(dict(plan=pi,batch=0,leaf=leaf,last=int(tr.lasts[node]),history=str(history)))
        a.grow(items)
    a.advance(8);a.trace_writer=None
    saver=DirectCheckpoint(folder/'restart',identity=identity)
    first=saver.start(a,writer,asynchronous=False)
    wrong=StreamingOpening(d,t,net,x,x,**{**opts,'fast_cf':False})
    try:saver.restore(wrong);raise AssertionError('Expected arithmetic configuration rejection')
    except ValueError as e:assert 'numerical/layout' in str(e)
    del wrong;gc.collect()
    b=StreamingOpening(d,t,net,x,x,**opts);restored=saver.restore(b);compare(a,b)
    # Continue while the image is written, including coalesced-page writes.
    a.trace_writer=writer;a.advance(4);a.trace_writer=None
    b.advance(4);compare(a,b)
    from scripts.pbs_checkpoint_resume import recover_direct
    tail=StreamingOpening(d,t,net,x,x,**opts)
    tail_result=recover_direct(tail,writer,max_tail=8,mode='replay');compare(a,tail)
    del tail;gc.collect()
    a.checkpoint_growth=writer.manifest['growth']
    saver.start(a,asynchronous=True)
    a.advance(6);saver.wait();b.advance(6);compare(a,b)
    c=StreamingOpening(d,t,net,x,x,**opts);loaded=saver.restore(c)
    assert c.iteration==20
    c.advance(6);compare(a,c)
    # Compaction is a second mutation path and must honour outstanding reads.
    saver.start(a,asynchronous=True)
    a.store.codec.pool.compact(v for row in a.store.frames.values() for v in row.values())
    saver.wait();a.advance(2);c.advance(2);compare(a,c)
    # A failed write cannot publish a mixed/new state or hang mutation guards.
    original=saver._write_tensor;counter=[0]
    def fail(f,z):
        counter[0]+=1
        if counter[0]==3:raise OSError('injected checkpoint write failure')
        return original(f,z)
    saver._write_tensor=fail
    saver.start(a,asynchronous=True)
    try:saver.wait();raise AssertionError('Expected injected failure')
    except RuntimeError:pass
    assert saver.latest()[1]['iteration']==26
    saver._write_tensor=original
    # Corruption is detected before state can be used.
    path,meta=saver.latest();target=path/'frames.bin'
    with target.open('r+b') as f:f.seek(0);old=f.read(1);f.seek(0);f.write(bytes([old[0]^1]))
    fresh=StreamingOpening(d,t,net,x,x,**opts)
    try:saver.restore(fresh);raise AssertionError('Expected corruption rejection')
    except ValueError as e:assert 'Corrupt checkpoint tensor' in str(e)
    with target.open('r+b') as f:f.seek(0);f.write(old)
    # Growth can be committed immediately after an image (at the same update).
    # This invalidates the restored child-path cache before any tail update.
    gfolder=folder/'growth_tail';gw=UpperTrace(gfolder,identity,create=True)
    ga=StreamingOpening(d,t,net,x,x,trace_writer=gw,**opts)
    ga.advance(4);ga.grow(writer.manifest['growth'][0]['expansions']);ga.advance(4)
    gs=DirectCheckpoint(gfolder/'restart',identity=identity);gs.start(ga,gw,asynchronous=False)
    ga.grow(writer.manifest['growth'][1]['expansions']);ga.advance(3)
    gb=StreamingOpening(d,t,net,x,x,**opts)
    growth_tail=recover_direct(gb,gw,max_tail=8,mode='replay');compare(ga,gb)
    result=dict(passed=True,exact=True,first=first,restore=restored,async_restore=loaded,tail=tail_result,growth_tail=growth_tail,
                updates=a.iteration,folder=str(folder),gates=['growth','growth_after_image','arithmetic_configuration','continued_updates','async_mutation','page_relocation','slab_compaction','failed_write','corruption'])
    atomic(OUT/'direct_checkpoint_gate.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
