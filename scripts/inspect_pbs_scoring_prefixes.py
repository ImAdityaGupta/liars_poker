"""Small read-only provenance check before reusing old evaluation prefixes."""
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
base=Path('artifacts/pbs_own_d1_20261119/A011/states')
for seat in (1,2):
    rows=[]
    for i in range(16):
        p=base/f'p{seat}_{i:04d}.pt';s=torch.load(p,map_location='cpu',weights_only=False)
        rows.append(dict(index=i,actions=s['actions'],history=str(s['history']),done=s['done']))
    print(json.dumps(dict(seat=seat,rows=rows)),flush=True)
