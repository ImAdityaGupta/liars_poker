"""Compare complete-tree reference/candidate traces, top state, and timing."""
import io
import json
import statistics
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_upper_trace import UpperTrace


def main(candidate='speed_full_fast_v2'):
    torch.set_num_threads(8)
    folders=[OUT/'speed_full_reference_v2',OUT/candidate]
    writers=[UpperTrace(p,json.loads((p/'trace.json').read_text())['identity']) for p in folders]
    assert writers[0].count==writers[1].count==5
    errors=[]
    for i in range(5):
        a,_=writers[0].record(i);b,_=writers[1].record(i)
        errors.append(max(float(np.abs(u-v).max()) for u,v in zip(a,b)))
    states=[]
    for w in writers:
        with (w.folder/w.manifest['checkpoint']).open('rb') as f:
            data=zstd.ZstdDecompressor().stream_reader(f).read()
        states.append(torch.load(io.BytesIO(data),map_location='cpu',weights_only=False))
    state_errors={}
    for name in ('reg','sums','p','value_sum'):
        state_errors[name]=max(float((u-v).abs().max()) for u,v in zip(states[0][name],states[1][name]))
    assert max(errors)<=2e-6 and max(state_errors.values())<=2e-6,(errors,state_errors)
    page_error=0.
    if 'pinned' in candidate:
        from scripts.pbs_paged_policy import load_page
        pages=list((folders[0]/'policy_5').glob('early_*.page'))
        assert len(pages)==165,len(pages)
        for page in pages:
            aa=load_page(page);bb=load_page(folders[1]/'policy_5'/page.name)
            for u,v in zip(aa['p'],bb['p']):
                page_error=max(page_error,float((u-v).abs().max()))
        assert page_error<=2e-6,page_error
    runs=[]
    for p in folders:
        rows=[json.loads(line) for line in (p/'training.jsonl').read_text().splitlines()]
        runs.append(dict(tag=p.name,seconds=[r['seconds_per_update'] for r in rows],
            median_last3=statistics.median(r['seconds_per_update'] for r in rows[-3:]),
            state_gib=rows[-1]['stored_state_gib'],pinned_gib=rows[-1]['pinned_gib'],gpu_gib=rows[-1]['gpu_allocated_gib']))
    result=dict(passed=True,trace_max_errors=errors,top_state_errors=state_errors,early_page_max_error=page_error,runs=runs,
                speedup=runs[0]['median_last3']/runs[1]['median_last3'])
    filename='speed_full_pinned_comparison.json' if 'pinned' in candidate else 'speed_full_async_comparison.json' if 'async' in candidate else 'speed_full_comparison.json'
    atomic(OUT/filename,result);event(stage='speed_full_comparison',**result)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='speed_full_fast_v2');main(p.parse_args().candidate)
