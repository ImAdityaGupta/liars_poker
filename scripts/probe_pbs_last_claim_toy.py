"""Finite exact exploitability check of the compact-policy optimizer on a toy."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tests.test_pbs_sog import toy
from scripts.pbs_last_claim_game import LastClaimGame
from scripts.run_pbs_last_claim_learning import Learner
from scripts.pbs_sog import SOGEngine
from scripts.pbs_gsg_search import GSGTree


@torch.no_grad()
def main():
    d,t,x,y=toy();d/=d.sum();game=LastClaimGame(d,t);tr=GSGTree(3,-1,0,'cpu',4)
    e=SOGEngine(tr,d,t,graph=False);x=y=d.new_ones(1,len(d));e.configure(x,y)
    for method,rate in [('rm',1.),('extragrad',.25),('extragrad',1.)]:
        l=Learner(game,method,rate)
        for it in range(2048):
            l.step()
            if it+1 not in (128,512,2048):continue
            policy=l.average();p=[]
            for seat in (0,1):
                p.append(torch.stack([policy[seat,int(tr.lasts[int(tr.parent[edge])])+1,:,int(tr.column[edge])]
                    for edge in tr.seat_edges[seat]],0)[None])
            reach=e.reaches(p,x,y)
            gap=sum(float((e.backup(p,reach,s,None,best_response=True)[0][:,0]*(x,y)[s]).sum()) for s in (0,1))
            print(json.dumps(dict(method=method,rate=rate,updates=it+1,exact_gap=gap)),flush=True)

if __name__=='__main__':main()
