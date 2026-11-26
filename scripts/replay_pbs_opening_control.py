"""Use the exactly scored CALL-prefix attacker as a control for D1-tail play.

Only replay the saved prefix and its cheap hybrid controls. No new C4 search,
no D1 queries, and no additional scored trajectories are needed.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import torch
from scripts.benchmark_pbs_cached_opening_attack import load,FIVE,OUT
from scripts.benchmark_pbs_block_d1 import setup
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_match_controls import action_correction
from scripts.run_pbs_sog import stats


@torch.no_grad()
def main(raw_only=False):
    started=time.perf_counter();d,t,_=setup()
    plan=load(FIVE/'openings/opening4ply_plus1m')
    saved=torch.load(OUT/'opening4ply_plus1m_p2_restricted.pt',weights_only=False,map_location='cpu')
    index=dict(zip(saved['histories'],range(len(saved['histories']))));actions=saved['actions'].to(d.device)
    exact=saved['result']['defender_win']
    control=None if raw_only else HybridRolloutControls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),t,
        counts=(256,),seed=2026112400,inference_rows=16384)
    folder=OUT/'c4_p2_prefix_then_d1';out=[];errors=[]
    for file in sorted((folder/'records').glob('*.json')):
        row=json.loads(file.read_text());joint=d.double()[None]/d.sum();history=0;correction=0.;frontier=False
        if control is not None:control.generator.manual_seed(row['seed']+70000000)
        for a in row['actions']:
            actor=history.bit_count()%2;last=history.bit_length()-1
            if actor==0 and history not in index:
                # Reference attacker CALLs here; C4/P2 wins iff latest claim is true.
                call=float((joint[0]*t[:,:,last].double()).sum())
                delta=row['score' if raw_only else 'controlled']-correction-call;frontier=True
                break
            if actor==0:p=torch.nn.functional.one_hot(actions[index[history]].long(),70).float()[None].transpose(1,2)
            else:p=plan.block(1).rows(history).to(d.device)[None].transpose(1,2)
            prob=action_marginal(joint,p,actor);prob/=prob.sum(1,keepdim=True)
            columns=torch.arange(70,device=d.device)[None];legal=columns>last+1;legal[:,0]=last>=0
            if control is not None:
                values=control.baselines([history],joint,p,prob,columns,legal,torch.tensor([last],device=d.device),actor,torch.tensor([1],device=d.device))
                correction+=float(action_correction(prob,values,torch.tensor([a],device=d.device))[0,0])
            joint=condition_action(joint,p[:,a].double(),actor)
            if a==0:
                p1=float((joint[0]*(t[:,:,last].double() if actor==1 else 1-t[:,:,last].double())).sum())
                error=abs((1-p1+correction)-row['score' if raw_only else 'controlled']);errors.append(error)
                assert error<2e-7,(file,error)
                delta=0.;break
            history|=1<<(a-1)
        else:raise RuntimeError('Missing terminal or frontier')
        out.append(dict(index=row['index'],frontier=frontier,delta=delta,prefix_controlled=exact+delta,
                        old_controlled=row['controlled']))
    result=dict(utc=utc(),raw_only=raw_only,n=len(out),frontier_trajectories=sum(r['frontier'] for r in out),
        exact_prefix_target_win_percent=100*exact,
        target_win=stats([r['prefix_controlled'] for r in out]),old_target_win=stats([r['old_controlled'] for r in out]),
        improvement_over_forced_call=stats([-r['delta'] for r in out]),
        max_replayed_terminal_error=max(errors,default=0),seconds=time.perf_counter()-started,rows=out)
    atomic(folder/('prefix_control_raw.json' if raw_only else 'prefix_control.json'),result);print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw-only',action='store_true');main(p.parse_args().raw_only)
