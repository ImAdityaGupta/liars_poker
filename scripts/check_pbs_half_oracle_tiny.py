"""Seconds-long CPU check of oracle solver logic on a tiny fixed game."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tests.test_pbs_simple_leaves import tiny
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_oracle_audit import HalfOracleEngine
from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
from scripts.pbs_call_depth import LayerCallDepthEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_core import normalize

if __name__=='__main__':
    torch.set_num_threads(1);d,t,c=tiny();torch.manual_seed(33)
    x,y=normalize(torch.rand(1,3)),normalize(torch.rand(1,3));net=HalfCallValue(d,t,c,width=16).eval()
    with torch.no_grad():
        for actor in (0,1):
            short=SharedMassTree(d,t,0,actor,depth=2);fulltree=HalfExtensionTree(d,t,0,actor)
            for mode in ('explicit','modified','current','average_exact','modified_linear_regret'):
                if mode=='explicit':r=LayerCallDepthEngine(fulltree,1,graph=False).run(x,y,512,values=True)
                else:
                    e=HalfOracleEngine(short,net,1,graph=False,oracle_mode=mode);e.run(x,y,512)
                    p=extend_half_policy(fulltree,short,e.pack(*e.averages[0]),x,y,net.call_payoff)
                    r=fulltree.evaluate(p,x,y)
                print(json.dumps(dict(actor=actor,mode=mode,gap=float(r['gap_percent'][0]),ev=float(r['ev'][0]))),flush=True)
