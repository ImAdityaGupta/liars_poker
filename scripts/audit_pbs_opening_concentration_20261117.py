"""Exact public-prefix concentration under the live attacker's opening choices."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import json,sys,time,sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack
from scripts.audit_pbs_opening_control_20261117 import read_decisions,ROOT,OUT

torch.set_num_threads(2);began=time.perf_counter()
d,t,c=game55('cpu');tree=Tree(d,t,-1,0,4,shared_calls=True)
mean=np.load(ROOT/'opening/mean.npy',mmap_mode='r')
engine=OpeningCallAttack(tree,mean,0)
engine.solve(fixed={h:v[0] for h,v in read_decisions(0).items()})
alive=engine.surviving_prefix_mass();order=torch.argsort(engine.prefix_masses,descending=True)
mass=engine.prefix_masses[order].numpy();cum=np.cumsum(mass)
db=sqlite3.connect(f'file:{ROOT/"queries_p1.sqlite"}?mode=ro',uri=True)
cached={int(h,16) for (h,) in db.execute('SELECT hid FROM block_arrays WHERE kind="decision"')};db.close()
histories=[int(tree.masks[int(n)]) for n in engine.prefix_nodes[order]]
coverage=sum(v for h,v in zip(histories,mass) if h in cached)
result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),surviving_mass=alive,
    supported_public_histories=int((mass>1e-12).sum()),
    roots_for_surviving_mass={str(f):int(np.searchsorted(cum,f*alive))+1 for f in (.5,.8,.9,.95,.99,.999)},
    expected_distinct_prefixes={str(n):float((-np.expm1(n*np.log1p(-mass))).sum()) for n in (20,64,128,256,512,1024,2048)},
    cached_prefix_mass=float(coverage),cached_fraction_of_surviving_mass=float(coverage/alive),
    top=[dict(claims=[j+1 for j in range(tree.k) if h>>j&1],probability=float(p)) for h,p in zip(histories[:20],mass[:20])],
    seconds=time.perf_counter()-began,
    caveat='Exact public prefix probability; does not collapse different private search states or claim all high-mass roots are strategically difficult. Expected distinct prefixes assumes IID whole-game prefix draws.')
(OUT/'opening_concentration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
