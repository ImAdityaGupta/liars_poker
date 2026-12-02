"""Numerical comparison of two completed pipeline throughput probes."""
import argparse
import io
import json
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_paged_policy import load_page


def main(a):
    torch.set_num_threads(8)
    folders=[OUT/a.reference,OUT/a.candidate]
    writers=[UpperTrace(p,json.loads((p/'trace.json').read_text())['identity']) for p in folders]
    assert writers[0].count==writers[1].count
    errors=[]
    for i in range(writers[0].count):
        u,_=writers[0].record(i);v,_=writers[1].record(i)
        errors.append(max(float(np.abs(aa-bb).max()) for aa,bb in zip(u,v)))
    states=[]
    for w in writers:
        with (w.folder/w.manifest['checkpoint']).open('rb') as f:
            data=zstd.ZstdDecompressor().stream_reader(f).read()
        states.append(torch.load(io.BytesIO(data),map_location='cpu',weights_only=False))
    state_errors={name:max(float((u-v).abs().max()) for u,v in zip(states[0][name],states[1][name]))
                  for name in ('reg','sums','p','value_sum')}
    failures=[]
    for name in state_errors:
        for u,v in zip(states[0][name],states[1][name]):
            try:torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
            except AssertionError as exc:failures.append(dict(part=name,error=str(exc)))
    if max(errors)>2e-6:failures.append(dict(part='trace',errors=errors))
    pages=list((folders[0]/'early').glob('*.page'));worst=0.
    for path in pages:
        u=load_page(path);v=load_page(folders[1]/'early'/path.name)
        for aa,bb in zip(u['p'],v['p']):
            worst=max(worst,float((aa-bb).abs().max()))
            try:torch.testing.assert_close(aa,bb,atol=2e-6,rtol=2e-5)
            except AssertionError as exc:failures.append(dict(part=path.name,error=str(exc)))
    result=dict(passed=not failures,reference=a.reference,candidate=a.candidate,trace_max_errors=errors,
                top_state_errors=state_errors,policy_pages=len(pages),policy_max_error=worst,failures=failures)
    atomic(OUT/f'{a.candidate}_comparison.json',result);event(stage='pipeline_comparison',**result)
    if failures:raise AssertionError(f'{len(failures)} strict numerical checks differ; complete metrics saved')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--candidate',required=True);main(p.parse_args())
