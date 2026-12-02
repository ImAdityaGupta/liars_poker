"""Size the existing local H152 reference before considering CPU-only use."""
from pathlib import Path
import json, torch, psutil

root=Path(__file__).resolve().parents[1]
p=root/'artifacts/pbs_six_frontier_20261201/reference_hybrid152k/average_policy'
state=torch.load(p/'hybrid_prefix.pt',map_location='cpu',weights_only=True)
def describe(x):
    if isinstance(x,torch.Tensor):return dict(shape=list(x.shape),dtype=str(x.dtype))
    if isinstance(x,dict):return {k:describe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return dict(length=len(x),sample=[describe(v) for v in x[:2]])
    return x
memory=psutil.virtual_memory()
print(json.dumps(dict(available_gib=memory.available/2**30,total_gib=memory.total/2**30,prefix=describe(state)),indent=2))
