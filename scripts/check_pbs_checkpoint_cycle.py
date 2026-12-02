"""Two updates -> durable image -> SIGKILL -> fresh process -> third update.

The reference process computes update 3 before being killed. Small mode also
overwrites the rotating upper checkpoint and commits extra growth afterward,
so rollback must restore all state rather than just decrementing a counter.
Full mode uses the measured uniform-six + ten-million-edge production layout.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_direct_checkpoint import DirectCheckpoint
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_streaming_opening import StreamingOpening


def emit(**row):
    print(json.dumps(row),flush=True)


def setup(a):
    torch.manual_seed(301130);torch.set_num_threads(8)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    if a.full:
        from scripts.pbs_six_frozen_game import frozen_game
        d,t,_,net,_,_=frozen_game(OUT/a.source,69)
        opts=dict(target_nodes=1200000,max_batch=64,max_host_gib=170,leaf_rows=16384)
    else:
        from scripts.pbs_continuation_game_engine import ContinuationGameBank
        h,k=32,12
        d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
        t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
        net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
        opts=dict(target_nodes=180,max_batch=3)
    x=d.new_full((1,len(d)),1/len(d))
    stream=StreamingOpening(d,t,net,x,x,**opts,precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,
        early_average=True,raw_children=True,raw_child_limit=2**30,fast_storage=True,fast_children=True,
        fast_readonly=True,fast_paths=True,child_pages=True,resident_averages=True,fused_pack=True,
        fast_cf=True,global_children=True,stable_children=True,merge_children=True,fast_calls=True,
        lazy_arena=True,progress=emit if a.full else None)
    stream.codec.pool.max_bytes=(192 if a.full else 4)*2**30
    return stream


def expansions(stream,a,leaf=0):
    if a.full:
        m=json.loads((OUT/a.source/'trace.json').read_text())
        source=UpperTrace(OUT/a.source,m['identity'])
        by_history={h:(pi,bi) for pi,p in enumerate(stream.plans) for bi,h in enumerate(p['histories'])}
        items=[]
        for growth in source.manifest.get('growth',[]):
            for old in growth['expansions']:
                mask=int(old['history']);low=mask&-mask;rest=mask^low;prefix=low|(rest&-rest)
                pi,bi=by_history[prefix];items.append(dict(old,plan=pi,batch=bi))
        return items
    from scripts.pbs_combinatorial_tree import CombinatorialTree
    items=[]
    for pi,p in enumerate(stream.plans[:3]):
        tr=CombinatorialTree(stream.truth.shape[-1],p['second'],0,'cpu',4)
        node=int(tr.boundary[leaf]);history=p['histories'][0]|(tr.masks[node]<<(p['second']+1))
        items.append(dict(plan=pi,batch=0,leaf=leaf,last=int(tr.lasts[node]),history=str(history)))
    return items


def state(stream,full):
    out=dict(iteration=stream.iteration,stage_start=stream.stage_start,
        top={name:[z.cpu().clone() for z in getattr(stream.top,name)] for name in ('reg','sums','p','value_sum')},
        counter=stream.top.counter.cpu().clone(),early=stream.early.host.cpu().clone(),frames={})
    avg=getattr(stream,'online_average',None)
    if avg is not None:
        if full:raise ValueError('Use the dedicated sampled full-average checkpoint check')
        out['online_average']=dict(metadata=avg.metadata(),arrays={})
        for key,shapes in avg.shapes.items():
            for name,shape in shapes.items():
                value=torch.empty(shape,device='cuda');avg.read_array(key,name,value)
                out['online_average']['arrays'][key,name]=value.cpu()
    if full:
        # Numerical inspection is after the final measured update. Retire its
        # graphs before allocating decode buffers, avoiding extra VRAM pressure.
        stream.release_gpu()
        import gc
        gc.collect();torch.cuda.empty_cache()
    # Small test compares every decoded value. Full test samples every frame;
    # restore itself verifies SHA256 of every byte of the checkpoint image.
    for key,row in stream.store.frames.items():
        for name,frame in row.items():
            if frame is None:out['frames'][key,name]=None;continue
            z=torch.empty(frame.shape,device='cuda')
            stream.codec.load(frame,z,name)
            z=z.flatten()
            if full:
                count=min(z.numel(),257)
                # Float32 linspace rounds large endpoints past numel-1.
                # Integer arithmetic is exact even for billion-element frames.
                idx=torch.arange(count,device='cuda',dtype=torch.int64)*(z.numel()-1)//max(1,count-1)
                z=z[idx]
            out['frames'][key,name]=z.cpu().clone()
            del z
    return out


def compare(actual,expected):
    errors=[]
    def walk(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for key in a:walk(a[key],b[key])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b):walk(x,y)
        elif torch.is_tensor(a):
            errors.append(float((a-b).abs().max()) if a.numel() else 0.)
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
        else:assert a==b,(a,b)
    walk(actual,expected)
    return max(errors,default=0.)


@torch.no_grad()
def worker(a):
    folder=OUT/a.tag;identity=dict(test='checkpoint_kill_cycle_v1',full=a.full,source=a.source)
    writer=UpperTrace(folder,identity,create=a.phase=='prepare')
    stream=setup(a);start=time.perf_counter()
    if a.phase=='prepare':
        stream.trace_writer=writer;stream.grow(expansions(stream,a));times=[]
        if a.online_average:stream.start_online_average(chunk=4096,max_gib=1)
        for _ in range(2):
            tick=time.perf_counter();stream.advance(1);times.append(time.perf_counter()-tick)
            emit(stage='cycle_update',update=stream.iteration,seconds=times[-1])
        saver=DirectCheckpoint(folder/'restart',identity=identity,progress=emit)
        saved=saver.start(stream,writer,asynchronous=False)
        tick=time.perf_counter();stream.advance(1);third=time.perf_counter()-tick
        torch.save(state(stream,a.full),folder/'expected_update3.pt')
        # Ensure the checkpoint's old rotating upper filename is overwritten.
        if not a.full:
            stream.advance(1)
            if not a.online_average:stream.grow(expansions(stream,a,leaf=1))
            stream.advance(1)
            frozen=folder/'frozen_upper.trace';os.link(writer.path,frozen)
            from scripts.pbs_six_common import sha
            atomic(folder/'frozen_trace_hash.json',{'sha256':sha(frozen)})
        atomic(folder/'ready_to_kill.json',dict(saved=saved,updates=times,third_seconds=third,
                                              trace_iteration=writer.count,elapsed=time.perf_counter()-start))
        emit(stage='intentional_SIGKILL',checkpoint_update=2,unsaved_trace_update=writer.count)
        os.kill(os.getpid(),signal.SIGKILL)
    else:
        from scripts.pbs_checkpoint_resume import recover_direct
        restored=recover_direct(stream,writer,mode='rollback',max_tail=1,progress=emit)
        assert stream.iteration==writer.count==2
        assert len(writer.manifest['growth'])==1
        # A second interruption here would reopen a valid rollback journal.
        reopened=UpperTrace(folder,identity)
        assert reopened.count==2
        reopened.restore_top(stream.top)
        tick=time.perf_counter();stream.advance(1);third=time.perf_counter()-tick
        expected=torch.load(folder/'expected_update3.pt',map_location='cpu',weights_only=False)
        error=compare(state(stream,a.full),expected)
        assert writer.count==3
        if not a.full:
            from scripts.pbs_six_common import sha
            assert sha(folder/'frozen_upper.trace')==json.loads((folder/'frozen_trace_hash.json').read_text())['sha256']
        # Compare every replay-policy record against the saved original third
        # via the numerical state comparison and require readable prefix.
        for i in range(writer.count):writer.record(i)
        report=dict(passed=True,full_size=a.full,max_absolute_error=error,recovery=restored,
                    next_update_seconds=third,elapsed_seconds=time.perf_counter()-start,
                    checkpoint_iteration=2,continued_iteration=3,frame_state_gib=stream.store.bytes/2**30,
                    compared='all decoded values' if not a.full else 'all upper/early values and 257 samples per compressed frame')
        atomic(folder/'cycle_passed.json',report);emit(**report)


def main(a):
    if a.phase:worker(a);return
    folder=OUT/a.tag
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    # Guard the full-size inspection path independently of the solver.
    for n in (0,1,2,2**24+2,2**28,10**9):
        count=min(n,257)
        idx=torch.arange(count,dtype=torch.int64)*(n-1)//max(1,count-1)
        assert not count or (int(idx[0])==0 and int(idx[-1])==n-1 and bool((idx<n).all()))
    args=[sys.executable,'-u','-m','scripts.check_pbs_checkpoint_cycle','--tag',a.tag,'--source',a.source]
    if a.full:args+=['--full']
    if a.online_average:args+=['--online-average']
    with (folder/'prepare.log').open('w') as f:
        p=subprocess.run(args+['--phase','prepare'],stdout=f,stderr=subprocess.STDOUT)
    if p.returncode!=-signal.SIGKILL or not (folder/'ready_to_kill.json').exists():
        raise RuntimeError(f'Prepare failed before intentional kill: exit {p.returncode}; see {folder}/prepare.log')
    emit(stage='fresh_process_restart',tag=a.tag)
    with (folder/'restore.log').open('w') as f:
        subprocess.run(args+['--phase','restore'],stdout=f,stderr=subprocess.STDOUT,check=True)
    print((folder/'cycle_passed.json').read_text(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--full',action='store_true')
    p.add_argument('--online-average',action='store_true')
    p.add_argument('--source',default='benchmark_full10m_topology');p.add_argument('--phase',choices=['prepare','restore'])
    main(p.parse_args())
