"""Restart at a durable full image; optional bounded replay is explicit."""
import io
import time
import torch
import zstandard as zstd
from scripts.pbs_direct_checkpoint import DirectCheckpoint,digest


@torch.no_grad()
def recover_direct(stream,writer,*,progress=None,max_tail=32,mode='rollback'):
    if mode not in ('rollback','replay'):raise ValueError('Unknown recovery mode')
    checkpoint=DirectCheckpoint(writer.folder/'restart',identity=writer.identity,progress=progress)
    # Reject incompatible journals before reading a 100+ GiB payload.
    _,metadata=checkpoint.latest();saved=metadata['trace_manifest']
    if saved is None:raise ValueError('Production resume requires a checkpointed trace manifest')
    n=metadata['iteration'];m=writer.count
    if n>m or saved['records']!=writer.disk_manifest()['records'][:n]:raise ValueError('Checkpoint does not match the committed trace prefix')
    if mode=='rollback':
        result=checkpoint.restore(stream)
        writer.rollback_to(saved,stream.top)
        stream.trace_writer=writer
        report=dict(**{k:v for k,v in result.items() if k!='trace_manifest'},
                    mode=mode,discarded_updates=m-n,tail_updates=0,tail_seconds=0.)
        if progress:progress(**report)
        return report
    if m-n>max_tail:raise ValueError(f'Checkpoint is {m-n} updates behind; refusing unbounded replay')
    upper_path=writer.folder/writer.manifest['checkpoint']
    if digest(upper_path)!=writer.manifest['checkpoint_sha256']:raise ValueError('Corrupt committed upper checkpoint')
    result=checkpoint.restore(stream)
    if progress:progress(**{k:v for k,v in result.items() if k!='trace_manifest'},tail_updates=m-n)
    growth=writer.manifest.get('growth',[]);loaded=len(saved.get('growth',[]));started=time.perf_counter()
    for index in range(n,m):
        while loaded<len(growth) and growth[loaded]['iteration']==stream.iteration:
            stream.grow(growth[loaded]['expansions']);loaded+=1
        kernel=writer.manifest['records'][index].get('metadata',{}).get('child_kernel','legacy')
        expected='fixed_tf32x3_v1' if stream.stable_children else 'legacy'
        if kernel!=expected:raise ValueError('Direct replay requires the same saved numerical kernel')
        stream.advance(1,record=False)
        if progress:progress(stage='checkpoint_tail',update=stream.iteration,updates=m,seconds=time.perf_counter()-started)
    # A growth commit can follow the last update without another update yet.
    while loaded<len(growth) and growth[loaded]['iteration']==stream.iteration:
        stream.grow(growth[loaded]['expansions']);loaded+=1
    if loaded!=len(growth):raise ValueError('Growth/tail sequence mismatch')
    with upper_path.open('rb') as f:
        raw=zstd.ZstdDecompressor().stream_reader(f).read()
    expected=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    # Growth resets averages after the upper checkpoint of that update.
    at_growth=bool(growth and growth[-1]['iteration']==m)
    for name in ('reg','p','sums','value_sum'):
        if at_growth and name in ('sums','value_sum'):continue
        for actual,wanted in zip(getattr(stream.top,name),expected[name]):
            torch.testing.assert_close(actual.cpu(),wanted,atol=2e-6,rtol=2e-5)
    stream.trace_writer=writer
    return dict(**{k:v for k,v in result.items() if k!='trace_manifest'},tail_updates=m-n,tail_seconds=time.perf_counter()-started)
