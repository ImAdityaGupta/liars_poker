"""Read-only CPU coverage audit of published hybrid average tables."""
import json
from math import comb
from pathlib import Path
import torch
from liars_poker.training.prefix_storage import load_prefix

torch.set_num_threads(2)
root=Path('artifacts/showdown_rank6_rotation_20261028/2v3-hybrid')
results=[]
for path in sorted(root.glob('snapshots/*/average_policy/hybrid_prefix.pt')):
    state=load_prefix(path.parent)
    tables=state['average']
    summary=[]
    for depth,table in enumerate(tables):
        h=21 if depth%2==0 else 56
        rows=seen=offset=0
        widths=[(69,1)] if depth==0 else [(69-last,comb(last,depth-1)) for last in range(depth-1,69)]
        for width,histories in widths:
            n=histories*h
            view=table[offset:offset+n*width].reshape(n,width)
            seen+=int((view.sum(1)>0).sum())
            rows+=n;offset+=n*width
        assert offset==table.numel()
        summary.append(dict(move=depth+1,rows=rows,visited_average_rows=seen,
                            visited_fraction=seen/rows))
    results.append(dict(snapshot=path.parent.parent.name,coverage=summary))
    del state,tables,table,view
print(json.dumps(results,indent=2))
