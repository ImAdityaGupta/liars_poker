"""Read existing rho block timestamps; never launches GPU work."""
import json
from pathlib import Path

root=Path('artifacts/cfr69_rho_meta_20261026/column_d1_s')
rows=[]
for start in (65536,131072):
    blocks=[]
    for index in range(start,start+4096,32):
        path=root/'column'/f'b_{index}.json'
        if not path.exists():break
        data=json.loads(path.read_text())
        assert data['public']==list(range(index,index+32))
        blocks.append((path.stat().st_mtime,len(data['public'])))
    if len(blocks)==128:
        span=max(t for t,n in blocks)-min(t for t,n in blocks)
        rows.append(dict(start=start,count=4096,completion_span_seconds=span,
                         approximate_histories_s=4064/span,
                         note='128 completed blocks; exclude first block from numerator. Queue overlap makes this approximate.'))
print(json.dumps(dict(windows=rows,progress=json.loads((root/'progress.json').read_text())),indent=2))
