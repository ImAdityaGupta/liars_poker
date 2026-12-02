"""Bounded direct replay matches the optional transposed trace cache exactly."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import shutil
import numpy as np
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_trace_columns import TraceColumns


def main():
    folder=Path(tempfile.mkdtemp(prefix='trace_storage_',dir=OUT))
    w=UpperTrace(folder,dict(test='bounded columns'),create=True)
    top=SimpleNamespace(reg=[torch.rand(2,3) for _ in (0,1)],sums=[torch.rand(2,3) for _ in (0,1)],
        p=[torch.rand(2,3) for _ in (0,1)],counter=torch.tensor(1.),value_sum=[torch.rand(2) for _ in (0,1)])
    rng=np.random.default_rng(291129)
    for i in range(5):w.append([rng.random((n,7),dtype=np.float32) for n in (4,10,4)],top)
    indices=[([0,2],[3,5]),([1,2,3],[1,2,9])]
    cached=TraceColumns(w,indices,chunk=2).build();direct=TraceColumns(w,indices,max_disk_gib=0).build()
    assert direct.direct and not cached.direct
    for pi in range(len(indices)):
        for a,b in zip(cached.read(pi),direct.read(pi)):torch.testing.assert_close(a,b,atol=0,rtol=0)
    atomic(OUT/'trace_storage_check.json',dict(passed=True,updates=w.count));shutil.rmtree(folder)
    print('Bounded direct replay matches cached trace columns')


if __name__=='__main__':main()
