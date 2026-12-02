"""Export two small trace slices for recovery benchmarking; CPU-only."""
import json
from pathlib import Path
import tarfile
import torch
from scripts.pbs_six_common import OUT,sha
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_stream_engine import partition_batches

source=OUT/'production_uniform6_10m_v1'
writer=UpperTrace(source,json.loads((source/'trace.json').read_text())['identity'])
assert writer.count==432
plans=partition_batches(69,1200000,64)
folder=OUT/'recovery432_probe';folder.mkdir(exist_ok=True)
picked=(17,35,95)
alltraces={}
for pi in picked:
    first=[(h&-h).bit_length()-1 for h in plans[pi]['histories']]
    response=[c*(139-c)//2+plans[pi]['second']-c for c in first]
    alltraces[pi]=dict(first=first,response=response,rows=[[],[],[]])
for t in range(writer.count):
    row,_=writer.record(t)
    for pi,item in alltraces.items():
        for target,z in zip(item['rows'],(row[0][item['first']],row[2][item['first']],row[1][item['response']])):
            target.append(torch.from_numpy(z.copy()))
for pi,item in alltraces.items():
    growth=[dict(iteration=g['iteration'],expansions=[v for v in g['expansions'] if v['plan']==pi]) for g in writer.manifest['growth']]
    torch.save(dict(plan=plans[pi],index=pi,traces=[torch.stack(z) for z in item['rows']],growth=growth,
        counters=writer.counters().tolist(),child_kernels=writer.child_kernels(),average_start=writer.manifest['growth'][-1]['iteration']),folder/f'partition_{pi}.pt')
archive=OUT/'recovery432_probe.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
    for p in folder.glob('partition_*.pt'):tar.add(p,arcname=p.name)
print(json.dumps(dict(bytes=archive.stat().st_size,sha256=sha(archive),partitions=list(picked))))
