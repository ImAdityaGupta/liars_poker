"""Real fixed-target, single-column diagnostic CPU/GPU equivalence and timing."""
import sys,json,gc
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,load,Columns,FourCFR,write_json
root=ROOT/'artifacts/showdown_2v5_meta_20261031'
sys.stdout=(root/'cfr_gpu_diagnostic_20261101.log').open('w',buffering=1);sys.stderr=sys.stdout
torch.set_num_threads(1)
g=Game(load(root/'baseline'))
from liars_poker.training.prefix_storage import load_prefix
fixed=load_prefix(root/'solves/p1_01/policy_02000',device='cuda')['average']
store=Columns(g,[root/'columns/d1_p1_01'],gather_workers=8,layout='interleaved')
results=[];reference=None
for staged in (False,True):
    s=FourCFR(g,store,0,seed=20261031,fixed=fixed)
    if staged:assert store.stage_single_column(), 'Unexpected GPU budget failure'
    seconds=[]
    for i in range(3):
        torch.use_deterministic_algorithms(i==0)
        seconds.append(s.update(32768,32768,524288)['seconds'])
        if i==0:
            tensors=[*s.regret,*s.average,s.menu]
            if reference is None:reference=[x.cpu() for x in tensors]
            else:
                for x,r in zip(tensors,reference):
                    xf,rf=x.flatten(),r.flatten()
                    for lo in range(0,len(xf),8*1024**2):
                        xx=xf[lo:lo+8*1024**2].cpu()
                        torch.testing.assert_close(xx,rf[lo:lo+len(xx)],rtol=0,atol=0)
    result=dict(gpu_resident=staged,seconds=seconds,median=float(np.median(seconds)),
                peak_gib=torch.cuda.max_memory_allocated()/2**30,update_check=True)
    results.append(result);write_json(root/'cfr_gpu_diagnostic_20261101.json',results);print(json.dumps(result),flush=True)
    del tensors,s;gc.collect();torch.cuda.empty_cache()
store.close()
