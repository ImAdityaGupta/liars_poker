"""Stream a restartable, verified S6 average-only export. No CUDA or solving."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import torch
from scripts.pbs_direct_checkpoint import digest, durable_json, fsync_dir
from scripts.pbs_checkpoint_policy import CheckpointOpening


def export(source, dest, expected):
    source, dest = Path(source), Path(dest)
    assert digest(source/'manifest.json') == expected
    meta = json.loads((source/'manifest.json').read_text())
    assert meta['iteration'] == 2580 and meta['policy']['complete']
    dest.mkdir(parents=True, exist_ok=True)
    progress = dest.parent/'export_progress.json'
    if (dest/'export_verified.json').exists():
        receipt = json.loads((dest/'export_verified.json').read_text())
        assert receipt['source_manifest'] == expected
        return receipt
    def note(stage, **kw):
        row=dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **kw)
        durable_json(progress, row);print(json.dumps(row), flush=True)
    entries=[copy.deepcopy(r) for r in meta['frames']
             if isinstance(r['key'],list) and r['key'][0]=='online_average']
    total=sum(v['payload']['bytes'] for r in entries for v in r['arrays'].values() if v)
    payload=dest/'frames.bin'
    existing=payload.stat().st_size if payload.exists() else 0
    assert existing<=total
    assert shutil.disk_usage(dest).free >= total-existing+2*2**30
    assert digest(source/'solver.pt') == meta['solver_sha256']
    started=time.monotonic();last=started;at=0;whole=hashlib.sha256()
    note('exporting_saved_average', bytes=existing, total_bytes=total)
    with (source/'frames.bin').open('rb') as src, payload.open('r+b' if existing else 'w+b') as dst:
        for row in entries:
            for v in row['arrays'].values():
                if v is None:continue
                assert v.get('scale') is None, 'Unexpected average scale payload'
                spec=v['payload'];length=spec['bytes'];h=hashlib.sha256()
                if existing >= at+length:
                    dst.seek(at);reader=dst
                else:
                    dst.seek(at);dst.truncate(at);src.seek(spec['offset']);reader=src
                left=length
                while left:
                    block=reader.read(min(left,16*2**20))
                    if not block:raise ValueError('Truncated average frame')
                    h.update(block);whole.update(block)
                    if reader is src:dst.write(block)
                    left-=len(block)
                assert h.hexdigest()==spec['sha256'], 'Average frame hash mismatch'
                spec['offset']=at;at+=length
                if time.monotonic()-last>10:
                    dst.flush();os.fsync(dst.fileno());last=time.monotonic()
                    note('exporting_saved_average',bytes=at,total_bytes=total,seconds=last-started)
        dst.flush();os.fsync(dst.fileno())
    state=torch.load(source/'solver.pt',map_location='cpu',weights_only=False)
    slim=dict(iteration=state['iteration'],upper={'sums':state['upper']['sums']},
              roots=state['roots'],online_average=state['online_average'])
    with (dest/'solver.tmp').open('wb') as f:
        torch.save(slim,f);f.flush();os.fsync(f.fileno())
    (dest/'solver.tmp').replace(dest/'solver.pt');del state,slim
    env=meta['environment'];assert digest(source/env['file'])==env['sha256']
    shutil.copyfile(source/env['file'],dest/env['file'])
    assert digest(dest/env['file'])==env['sha256']
    meta.update(version='online_policy_v1',frames=entries,frames_bytes=at,
                solver_sha256=digest(dest/'solver.pt'),trace_manifest=None)
    durable_json(dest/'manifest.json',meta);fsync_dir(dest)
    note('checking_export_policy_rows',bytes=at,total_bytes=total)
    a=CheckpointOpening.load(source,cached_chunks=4);b=CheckpointOpening.load(dest,cached_chunks=4)
    histories=[0]+[(1<<ply)-1 for ply in range(1,9)]
    histories += [sum(1<<c for c in range(start,start+ply))
                  for start in (3,12,28,50) for ply in (1,2,4,6)]
    checks=0
    for history in histories:
        assert a.covers(history)==b.covers(history)
        if not a.covers(history):continue
        torch.testing.assert_close(a.rows(history),b.rows(history),rtol=0,atol=0);checks+=1
    assert a.metrics==b.metrics
    assert not torch.cuda.is_initialized()
    files=[]
    for name in ('frames.bin','solver.pt','environment.pt','manifest.json'):
        p=dest/name
        files.append(dict(path=name,bytes=p.stat().st_size,
                          sha256=whole.hexdigest() if name=='frames.bin' else digest(p)))
    receipt=dict(passed=True,source_manifest=expected,source=str(source),files=files,
                 total_bytes=sum(r['bytes'] for r in files),policy_rows_identical=checks,
                 metrics=b.metrics,requires_replay=False,resumable=False,seconds=time.monotonic()-started)
    durable_json(dest/'export_verified.json',receipt);note('export_verified',**receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True);p.add_argument('--sha',required=True)
    a=p.parse_args();torch.set_num_threads(2);export(a.source,a.destination,a.sha)
