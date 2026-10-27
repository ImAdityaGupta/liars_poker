"""Package small benchmark evidence; leave all continuation data in place."""
import argparse
import json
from pathlib import Path
import tarfile

ap=argparse.ArgumentParser();ap.add_argument('--production',action='store_true');a=ap.parse_args()
root=Path('artifacts/cfr69_rho_meta_20261026/column_d1_s' if a.production else 'artifacts/cfr69_machine_benchmark')
column=root/'column' if a.production else root/'d1_production_window/column'
blocks=[];public=[]
for p in column.glob('b_*.json'):
    i=int(p.stem[2:])
    if 65536<=i<67584:
        d=json.loads(p.read_text());public.extend(d['public']);blocks.append((p.stat().st_mtime,len(d['public'])))
assert sorted(public)==list(range(65536,67584)),len(public)
span=max(t for t,n in blocks)-min(t for t,n in blocks)
first=min(blocks)[1]
window=dict(start=65536,count=2048,blocks=len(blocks),seconds=span,
            approximate_histories_s=(2048-first)/span,
            note='Read-only completion timestamps, excluding the first block; queue-boundary overlap remains.')
(root/'matched_window_2048.json').write_text(json.dumps(window,indent=2))
if not a.production:
    import numpy as np
    if (root/'mu_confirmation/values.npy').exists():
        values=np.load(root/'mu_confirmation/values.npy',mmap_mode='r')
        assert values.shape==(256,14160) and np.isfinite(values).all()
        assert values.min()>=-1 and values.max()<=1
        (root/'mu_table_check.json').write_text(json.dumps(dict(shape=list(values.shape),finite=True,
                 minimum=float(values.min()),maximum=float(values.max())),indent=2))
    paths=list(root.glob('*.json'))+list(root.glob('*.log'))+list(root.glob('*.txt'))
    for child in root.iterdir():
        if child.is_dir():
            paths+=list(child.glob('*.json'))+list(child.glob('gpu.csv'))
    with tarfile.open(root/'records.tar.gz','w:gz') as archive:
        for p in sorted(set(paths)):archive.add(p,arcname=str(p.relative_to(root)))
print(json.dumps(window,indent=2))
