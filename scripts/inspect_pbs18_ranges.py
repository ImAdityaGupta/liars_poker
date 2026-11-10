"""Read-only range-support counts and timing summary."""
import json
from pathlib import Path
import torch
root=Path('artifacts/pbs18_20261103/iterative')
for filename in ('requests01.pt','requests02.pt','requests03.pt'):
    rows=torch.load(root/filename,weights_only=False)
    counts=[]
    for (last,actor),(x,y) in rows.items():
        if last>3:continue
        supported=(x>0).all(1)&(y>0).all(1)
        counts.append(dict(last=last,actor=actor,n=len(x),full_support=int(supported.sum())))
    print(json.dumps(dict(file=filename,rows=counts)))
