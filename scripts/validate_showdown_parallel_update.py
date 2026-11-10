"""Deterministic real-checkpoint validation of the selected 16-worker path."""
import sys,json,gc
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,load,Columns,FourCFR,write_json
root=ROOT/'artifacts/showdown_2v5_meta_20261031'
sys.stdout=(root/'cfr_deterministic_check_20261101.log').open('w',buffering=1);sys.stderr=sys.stdout
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
g=Game(load(root/'baseline'))
store=Columns(g,[root/'columns'/n for n in ('selfplay','call_p1','d1_p1_00','d1_p1_01')])
s=FourCFR(g,store,0);reference=None;results=[]
for workers in (0,16):
    store.configure_gather(workers);s.restore(root/'solves/p1_02/checkpoint.pt')
    timing=s.update(32768,32768,524288)
    tensors=[*s.regret,*s.average,s.menu]
    if reference is None:reference=[x.cpu() for x in tensors]
    else:
        for x,r in zip(tensors,reference):
            xf,rf=x.flatten(),r.flatten()
            for lo in range(0,len(xf),8*1024**2):
                xx=xf[lo:lo+8*1024**2].cpu()
                torch.testing.assert_close(xx,rf[lo:lo+len(xx)],rtol=0,atol=0)
    results.append(dict(workers=workers,**timing));print(json.dumps(results[-1]),flush=True)
write_json(root/'cfr_deterministic_check_20261101.json',dict(bitwise_equal=True,updates=results))
store.close()
