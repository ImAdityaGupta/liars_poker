"""Tiny live timing of batched compatibility/marginal checks; no search solve."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30

torch.set_num_threads(1);d,_,_=game30('cuda');dd=d.double()
result=dict(hand_types=len(d),joint_pairs=d.numel(),impossible_pairs=int((d==0).sum()),
            note='Measured alongside training; includes GPU contention and host synchronization',batches=[])
for n in (128,1024,2048):
    x=torch.rand(n,35,device='cuda');x/=x.sum(1,keepdim=True);y=x.flip(1)
    def check():
        joint=x.double()*(y.double()@dd.T)
        invalid=joint.sum(1)==0
        return int(invalid.sum())
    for _ in range(3):check()
    torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(30):check()
    elapsed=time.perf_counter()-start
    result['batches'].append(dict(roots=n,milliseconds_per_check=elapsed/30*1000))
print(json.dumps(result),flush=True)
Path('artifacts/pbs30_20261104/main/support_timing.json').write_text(json.dumps(result,indent=2))
