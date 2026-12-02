"""CPU check: checkpoint corruption and exact frozen-prefix archive transport."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import tempfile
import numpy as np
import torch
from scripts.pbs_six_common import OUT,atomic,sha
from scripts.pbs_upper_trace import UpperTrace
from scripts.preserve_pbs_six_runtime import policy


def main():
    folder=Path(tempfile.mkdtemp(prefix='archive_check_',dir=OUT));live=folder/'live';frozen=folder/'frozen'
    top=SimpleNamespace(reg=[torch.rand(2,3) for _ in (0,1)],sums=[torch.rand(2,3) for _ in (0,1)],
        p=[torch.rand(2,3) for _ in (0,1)],counter=torch.tensor(1.),value_sum=[torch.rand(2) for _ in (0,1)])
    w=UpperTrace(live,dict(test='archive'),create=True)
    arrays=[np.random.default_rng(i).random((3,5),dtype=np.float32) for i in range(3)]
    w.append(arrays,top);w.restore_top(top)
    checkpoint=live/w.manifest['checkpoint'];saved=checkpoint.read_bytes()
    checkpoint.write_bytes(saved[:-1]+bytes([saved[-1]^1]))
    try:w.restore_top(top)
    except ValueError as e:assert 'Corrupt upper checkpoint' in str(e)
    else:raise AssertionError('Corruption went undetected')
    checkpoint.write_bytes(saved)
    frozen.mkdir();os.link(w.path,frozen/'upper.trace');shutil.copyfile(checkpoint,frozen/'upper.pt.zst')
    manifest=w.disk_manifest();manifest['checkpoint']='upper.pt.zst';atomic(frozen/'trace.json',manifest)
    (frozen/'upper.page').write_bytes(b'test page');torch.save(dict(x=torch.ones(2)),frozen/'environment.pt')
    atomic(frozen/'policy.json',dict(upper=dict(file='upper.page'),environment=dict(file='environment.pt')))
    old_size=w.manifest['committed_bytes'];w.append(arrays,top)
    assert (frozen/'upper.trace').stat().st_size>old_size
    output=folder/'policy.tar.zst';policy(frozen,output)
    receipt=json.loads(output.with_suffix('.zst.json').read_text())
    assert receipt['files']['upper.trace']!=sha(frozen/'upper.trace')
    atomic(OUT/'archive_check.json',dict(passed=True,frozen_bytes=old_size,live_bytes=w.path.stat().st_size))
    shutil.rmtree(folder);print('Frozen-prefix archive and checksum checks passed')


if __name__=='__main__':main()
