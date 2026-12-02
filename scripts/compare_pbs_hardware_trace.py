"""CPU-only numerical comparison of downloaded whole-update benchmarks."""
import argparse
import io
import json
from pathlib import Path
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_upper_trace import UpperTrace


def compare(reference,candidate):
    folders=[Path(reference),Path(candidate)]
    writers=[UpperTrace(p,json.loads((p/'trace.json').read_text())['identity']) for p in folders]
    assert writers[0].count==writers[1].count
    differences=[];failures=[]
    for index in range(writers[0].count):
        left=writers[0].record(index)[0];right=writers[1].record(index)[0]
        differences.append(max(float(np.max(np.abs(a-b))) for a,b in zip(left,right)))
        for a,b in zip(left,right):
            if not np.allclose(a,b,atol=2e-6,rtol=2e-5):failures.append(f'trace/{index}')
    states=[]
    for writer in writers:
        with (writer.folder/writer.manifest['checkpoint']).open('rb') as f:
            raw=zstd.ZstdDecompressor().stream_reader(f).read()
        states.append(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
    errors={}
    for name in ('reg','p','sums','value_sum'):
        errors[name]=max(float((a-b).abs().max()) for a,b in zip(states[0][name],states[1][name]))
        for a,b in zip(states[0][name],states[1][name]):
            if not torch.allclose(a,b,atol=2e-6,rtol=2e-5):failures.append(name)
    return dict(passed=not failures,reference=str(reference),candidate=str(candidate),
                trace_max_errors=differences,upper_max_errors=errors,failures=failures,
                atol=2e-6,rtol=2e-5)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reference');p.add_argument('candidate');p.add_argument('--output')
    a=p.parse_args();torch.set_num_threads(4);result=compare(a.reference,a.candidate)
    if a.output:Path(a.output).write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
