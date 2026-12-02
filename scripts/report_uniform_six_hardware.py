"""CPU-only comparison of downloaded benchmark traces and rental costs."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_upper_trace import UpperTrace

ROOT=Path('artifacts/pbs_uniform_six_20261129')
archive=ROOT/'pipeline_results/hardware-reference-results.tar.gz'
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()=='66026d5af73970e482253baaa3b35375f12dc1cef8df98bbfb30f9889d172967'
refs=ROOT/'hardware_results/reference'
with tarfile.open(archive) as tar:tar.extractall(refs,filter='data')
candidate=ROOT/'hardware_results/63232151/results'
summary=json.loads((candidate/'hardware/summary.json').read_text())
out=[]
for i,(name,refname) in enumerate([('grown','pipeline_grown_stable_v3'),('full10m','pipeline_full10m_stable_v1')]):
    folders=[refs/refname,candidate/('hardware_'+name)]
    traces=[UpperTrace(p,json.loads((p/'trace.json').read_text())['identity']) for p in folders]
    assert traces[0].count==traces[1].count==6
    worst=0.
    for t in range(6):
        for a,b in zip(traces[0].record(t)[0],traces[1].record(t)[0]):
            assert np.isfinite(a).all() and np.isfinite(b).all()
            worst=max(worst,float(np.abs(a-b).max()))
    states=[]
    for p,tr in zip(folders,traces):
        with (p/tr.manifest['checkpoint']).open('rb') as f:
            raw=zstd.ZstdDecompressor().stream_reader(f).read()
        states.append(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False))
    errors={n:max(float((a-b).abs().max()) for a,b in zip(states[0][n],states[1][n])) for n in ('reg','p','sums','value_sum')}
    refhash={Path(line.split()[1]).name:line.split()[0] for line in (refs/f'reference_early_{name}.sha256').read_text().splitlines()}
    chash=summary['results'][i]['early_hashes']
    mismatches=[n for n,h in refhash.items() if chash.get(n)!=h]
    reference=json.loads((folders[0]/'complete.json').read_text())
    a=reference['median_last3'];b=summary['results'][i]['complete']['median_last3']
    out.append(dict(topology=name,reference_seconds=a,new5090_seconds=b,speedup=a/b,
        reference_usd_per1000_updates=a*1000/3600*.6444444444,
        new5090_usd_per1000_updates=b*1000/3600*.9611111111,
        new5090_150GB_usd_per1000_updates=b*1000/3600*1.0166666667,
        trace_max_error=worst,upper_errors=errors,early_pages=len(refhash),early_hash_mismatches=mismatches))
result=dict(results=out,pro6000='20-minute first-topology timeout; incomplete second update, not a valid warmed median',
    h100='Not tested: upload approval pending; stopped to avoid idle compute charges')
Path('docs/data/pbs_uniform_six_hardware_20261129.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
