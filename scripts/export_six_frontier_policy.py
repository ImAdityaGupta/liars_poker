"""Publish a directly playable policy from a live, paused streamed solver.

Only exact average sums are copied. Regrets remain in the live solver and in
the protected source checkpoint. This artifact deliberately cannot resume CFR.
"""
import os,time,copy,shutil
from pathlib import Path
import torch
from scripts.pbs_direct_checkpoint import DirectCheckpoint,numerical_layout,digest,durable_json,fsync_dir

@torch.no_grad()
def export(stream,folder,identity,progress=None):
    folder=Path(folder);parent=folder.parent;parent.mkdir(parents=True,exist_ok=True)
    if folder.exists():raise FileExistsError(folder)
    avg=stream.online_average
    assert avg is not None and avg.start+avg.count==stream.iteration
    torch.cuda.synchronize()
    size=sum(frame.payload.numel()*frame.payload.element_size() for frame in avg.frames.values() if frame is not None)
    if shutil.disk_usage(parent).free<size+2*2**30:raise OSError('Insufficient space for a complete policy export')
    stage=folder.with_name(folder.name+'.partial')
    if stage.exists():raise FileExistsError(f'Unpublished export exists: {stage}')
    stage.mkdir();writer=DirectCheckpoint(parent);writer._synced=0;entries=[];began=time.perf_counter();last=began
    with (stage/'frames.bin').open('wb',buffering=0) as f:
        for key,frame in avg.frames.items():
            if frame is None:
                entries.append(dict(key=('online_average',*key),arrays={'sum':None}));continue
            assert frame.scale is None and not frame.payload.is_cuda
            spec=dict(payload=writer._write_tensor(f,frame.payload),scale=None,numel=frame.numel,
                shape=list(frame.shape),precision=frame.precision,raw12=frame.raw12,split12=frame.split12)
            entries.append(dict(key=('online_average',*key),arrays={'sum':spec}))
            if progress and time.perf_counter()-last>10:
                last=time.perf_counter();progress(stage='policy_export',update=stream.iteration,gib=f.tell()/2**30,seconds=last-began)
        f.flush();os.fsync(f.fileno());written=f.tell()
        if hasattr(os,'posix_fadvise'):os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    state=dict(iteration=stream.iteration,upper={'sums':[v.cpu() for v in stream.top.sums]},
        roots=[v.cpu() for v in stream.roots],online_average=copy.deepcopy(avg.metadata()))
    with (stage/'solver.pt').open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    env=Path(stream.frozen_environment);os.link(env,stage/'environment.pt')
    manifest=dict(version='online_policy_v1',identity=identity,iteration=stream.iteration,frames=entries,
        frames_bytes=written,solver_sha256=digest(stage/'solver.pt'),trace_manifest=None,
        environment=dict(file='environment.pt',sha256=digest(env)),
        extra=dict(numerical_layout=numerical_layout(stream),resumable=False),
        policy=dict(format='sparse_online_average_v1',complete=True,average_start=avg.start,
            average_updates=avg.count,requires_replay=False,later_recipe=dict(gadget_alpha=.5,
                updates=1024,extra_edges=65536,growth_passes=4,selection_updates=16,max_depth=8,terminal_cutoff=10)))
    durable_json(stage/'manifest.json',manifest);fsync_dir(stage);stage.rename(folder);fsync_dir(parent)
    return dict(path=str(folder),iteration=stream.iteration,average_start=avg.start,average_updates=avg.count,
        bytes=written,seconds=time.perf_counter()-began,resumable=False,requires_replay=False)
