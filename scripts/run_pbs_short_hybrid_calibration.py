"""Calibrate the SAME short-reply approximation on hybrid, not exact hybrid D1."""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs18_core import Tree
from scripts.pbs_general_block_response import Topology
from scripts.pbs_opening_call_attack import hybrid_realization_mean
from liars_poker.training.prefix_storage import load_prefix
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_ragged_reply import ShortReplySuffix
from scripts.pbs_surrogate_attacker import SurrogatePopulation
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.run_pbs_surrogate_audit import OUT,event,summary
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def next_call_values(joint,actual,actor,seat,truth,last):
    # Counterfactual baseline uses the scoring joint only, never attacker choice.
    win=truth if actor==seat else 1-truth
    byhand=torch.einsum('bij,ija->bai' if actor==0 else 'bij,ija->baj',joint,win)
    numerator=(actual[:,1:]*byhand).sum(2)
    callwin=1-truth[:,:,last].permute(2,0,1) if actor==seat else truth[:,:,last].permute(2,0,1)
    callweight=actual[:,0,:,None] if actor==0 else actual[:,0,None,:]
    calls=(joint*callweight*callwin).sum((1,2))
    prob=action_marginal(joint,actual,actor)
    return torch.cat((calls[:,None],numerator),1)/prob.clamp_min(1e-300),prob


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    d,t,c=setup();torch.set_num_threads(2);event(kind='matched_hybrid_calibration_load')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    cpu=Tree(d.cpu(),t.cpu(),-1,0,depth=4,shared_calls=True)
    state=load_prefix('artifacts/reference_hybrid152k/average_policy')
    mean=hybrid_realization_mean(cpu,state['average'],hybrid.spec,c.cpu());topo=Topology(cpu);del state,cpu;gc.collect()
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=a.updates)
    pop=SurrogatePopulation(d,t,suffix,0,topo,mean);attack=BlockD1(pop)
    scores=[];corrected=[];began=time.perf_counter()
    rng=np.random.default_rng(2011703)
    for begin in range(0,a.games,a.batch):
        n=min(a.batch,a.games-begin);hist=[0]*n;joint=(d.double()/d.double().sum())[None].repeat(n,1,1)
        active=np.arange(n);cv=torch.zeros(n,device=d.device,dtype=torch.float64);values=np.empty(n);adjusted=np.empty(n)
        for ply in range(70):
            if not hist:break
            actor=ply%2
            if actor==0:p=hybrid.tensor_probabilities(hist,actor).permute(0,2,1).double();p/=p.sum(1,keepdim=True)
            else:
                choice=torch.tensor(attack.choices(hist),device=d.device)
                p=(choice[:,None,:]==torch.arange(70,device=d.device)[None,:,None]).double()
            last=torch.tensor([max(0,h.bit_length()-1) for h in hist],device=d.device)
            base,prob=next_call_values(joint,p,actor,0,t.double(),last);prob/=prob.sum(1,keepdim=True)
            u=torch.tensor(rng.random(len(hist)),device=d.device)
            action=(prob.cumsum(1)<=u[:,None]).sum(1).clamp_max(69)
            cv+=(prob*base).sum(1)-base.gather(1,action[:,None]).squeeze(1)
            likelihood=p[torch.arange(len(hist),device=d.device),action]
            joint=condition_action(joint,likelihood,actor)
            ended=action==0
            if ended.any():
                payoff=t[:,:,last[ended]].permute(2,0,1).double()
                if actor==0:payoff=1-payoff
                val=(joint[ended]*payoff).sum((1,2));ids=ended.cpu().numpy()
                values[active[ids]]=val.cpu().numpy();adjusted[active[ids]]=(val+cv[ended]).cpu().numpy()
            keep=~ended;act=action.cpu().tolist();mask=keep.cpu().numpy()
            hist=[h|(1<<(v-1)) for h,v,k in zip(hist,act,mask) if k]
            active=active[mask];joint=joint[keep];cv=cv[keep]
        assert not hist
        scores.extend(values);corrected.extend(adjusted)
        result=dict(updates=a.updates,raw=summary(scores),next_call_control=summary(corrected),seconds=time.perf_counter()-began,
            query_histories=len(attack.cache),short_reply_rows=suffix.rows,short_setup_seconds=suffix.setup_seconds,
            short_solve_seconds=suffix.solve_seconds)
        atomic_json(OUT/f'matched_hybrid_short{a.updates}.json',result)
        event(kind='matched_hybrid_calibration_progress',**result)
    np.savez_compressed(OUT/f'matched_hybrid_short{a.updates}_scores.npz',raw=scores,corrected=corrected)
    event(kind='matched_hybrid_calibration_complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=64);p.add_argument('--games',type=int,default=256)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--wait-pid',type=int);main(p.parse_args())
