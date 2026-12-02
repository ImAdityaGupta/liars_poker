"""Freeze and verify the paused full checkpoint without resuming CFR."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import time

import torch
from scripts.pbs_six_frontier_study import OUT, atomic, event

BASE = Path('/root/liars_poker')
RUN = BASE/'artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    start = time.perf_counter()
    assert (RUN/'STOP').exists(), 'Trainer must stay paused'
    status = json.loads((RUN/'status.json').read_text())
    assert status['stage'] == 'paused_at_committed_update', status
    launch = json.loads((RUN/'launch.json').read_text())
    proc = Path(f'/proc/{launch["pid"]}/stat')
    assert not proc.exists() or proc.read_text().split()[2] == 'Z', 'Trainer still alive'
    pointer = json.loads((RUN/'restart/LATEST.json').read_text())
    source = RUN/'restart'/pointer['generation']
    assert digest(source/'manifest.json') == pointer['manifest_sha256']
    meta = json.loads((source/'manifest.json').read_text())
    assert meta['iteration'] == status['update']
    assert meta['policy']['complete'] and not meta['policy']['requires_replay']
    assert meta['policy']['average_start'] == 2262
    assert meta['policy']['average_updates'] == meta['iteration'] - 2262
    assert (source/'frames.bin').stat().st_size == meta['frames_bytes']
    assert digest(source/'solver.pt') == meta['solver_sha256']
    assert digest(source/meta['environment']['file']) == meta['environment']['sha256']

    # Hard links preserve the evaluated generation across future rolling saves,
    # without writing a second 177 GiB copy. Published generations are immutable.
    frozen = OUT/'source_checkpoint'
    frozen.mkdir(exist_ok=True)
    for name in ('manifest.json', 'solver.pt', 'frames.bin', meta['environment']['file']):
        dst = frozen/name
        if not dst.exists():
            os.link(source/name, dst)
        assert os.path.samefile(source/name, dst)
    config = dict(source=str(frozen), original_generation=str(source),
                  manifest_sha256=pointer['manifest_sha256'], update=meta['iteration'],
                  tag=f'six{meta["iteration"]}', average_start=2262,
                  average_updates=meta['policy']['average_updates'],
                  instance=63415361, panels={'H152':128, '2x2_50':128, 'N0':128, 'N2':192},
                  checkpoint_bytes=meta['frames_bytes'])
    atomic(OUT/'frozen_policy.json', config)
    atomic(OUT/'resume.json', dict(launch=launch, checkpoint=pointer,
        average_start=2262, replay_updates_needed=0,
        note='Resume original frozen runtime and exact launch command; remove STOP only when resuming.'))
    command = launch['command']
    assert '--resume' in command and '--pause-after-update' not in command
    resume = ('#!/bin/bash\nset -euo pipefail\n'
              f'cd {shlex.quote(launch["cwd"])}\n'
              f'if [ -e {shlex.quote(str(RUN/"STOP"))} ]; then mv '
              f'{shlex.quote(str(RUN/"STOP"))} {shlex.quote(str(OUT/"STOP_before_resume"))}; fi\n'
              'export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu\n'
              f'exec {shlex.join(command)}\n')
    (OUT/'resume_training.sh').write_text(resume)

    # Stream every saved tensor through its recorded hash; bounded 8 MiB RAM.
    specs = []
    for row in meta['frames']:
        for frame in row['arrays'].values():
            if frame:
                specs.extend(frame[key] for key in ('payload','scale') if frame[key] is not None)
    done = 0
    tick = time.perf_counter()
    with (frozen/'frames.bin').open('rb', buffering=0) as f:
        for spec in sorted(specs, key=lambda z:z['offset']):
            f.seek(spec['offset']); left=spec['bytes']; h=hashlib.sha256()
            while left:
                data=f.read(min(left, 8*2**20))
                assert data, 'Truncated checkpoint'
                h.update(data);left-=len(data);done+=len(data)
            assert h.hexdigest()==spec['sha256'], 'Checkpoint tensor hash mismatch'
            if time.perf_counter()-tick>15:
                event(stage='checkpoint_hash_verification',gib=done/2**30,total_gib=meta['frames_bytes']/2**30)
                tick=time.perf_counter()
    from scripts.pbs_checkpoint_policy import CheckpointOpening
    torch.set_num_threads(4)
    opening=CheckpointOpening.load(frozen,cached_chunks=4)
    histories=[0,1,3,7,15,31,sum(1<<c for c in (3,8,13,18,23))]
    selected=next(int(h) for h in opening.children if int(h).bit_length()<68)
    histories.extend((selected, selected | (1<<selected.bit_length())))
    for history in histories:
        assert opening.covers(history)
        rows=opening.rows(history)
        assert torch.isfinite(rows).all() and (rows>=0).all()
        torch.testing.assert_close(rows.sum(-1),torch.ones(len(rows)),atol=2e-6,rtol=2e-6)
        if history:assert (rows[:,1:history.bit_length()+1]==0).all()
        else:assert (rows[:,0]==0).all()
    state=torch.load(frozen/'solver.pt',map_location='cpu',weights_only=False)
    assert int(state['upper']['counter'])==meta['iteration']
    assert state['online_average']['count']==meta['policy']['average_updates']
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,checkpoint=config,verified_tensors=len(specs),
                verified_bytes=done,policy_rows_checked=len(histories)*246,
                preserved_regret_counter=meta['iteration'],replayed_updates=0,
                seconds=time.perf_counter()-start)
    atomic(OUT/'checkpoint_verified.json',result)
    event(stage='checkpoint_verified',update=meta['iteration'],seconds=result['seconds'])


if __name__=='__main__':main()
