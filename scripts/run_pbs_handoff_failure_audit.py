"""Inspect actual versus internally assumed hand mass at scored GSG handoffs."""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55,SPEC
from liars_poker.env import rules_for_spec
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_ragged_reply import ShortReplySuffix
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_rectangular_search import compact_root
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,event,summary
from scripts.run_pbs30 import atomic_json


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    d,t,c=setup();tag='GSG';hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
    attack=BlockD1(SurrogatePopulation(d,t,suffix,0,topo,mean));rows=[];rules=rules_for_spec(SPEC)
    paths=sorted((OUT/'confirm'/'short64'/tag/'records').glob('p1_*.json'))
    for path in paths:
        r=json.loads(path.read_text());actions=r['actions']
        if len(actions)<5 or actions[3]==0:continue
        h=sum(1<<(c-1) for c in actions[:3]);root=h|(1<<(actions[3]-1))
        if topo.route(0,root)[2]!=root:continue
        state=torch.load(SOURCE/tag/'states'/f"p1_{r['index']:04d}.pt",map_location='cpu',weights_only=False)
        assert state['history']==h and not state['done']
        choice=attack.choices([h])[0]
        columns,p,b=state['remaining'][h];columns=torch.as_tensor(columns,device=d.device)
        actual=(torch.as_tensor(choice,device=d.device)[None,None]==columns[None,:,None]).float()
        joint=state['joint'].to(d.device);prob=action_marginal(joint,actual,1);prob/=prob.sum(1,keepdim=True)
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
        selected=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),len(columns)-1)
        assert int(columns[selected])==actions[3],('Attacker replay changed',r['index'])
        joint=condition_action(joint,actual[:,selected].double(),1)[0]
        x=state['x'].to(d.device);y=valid_range(state['y'].to(d.device)*b[:,selected].to(d.device))
        _,_,_,_,mapping=compact_root(d,t,x,y,budget=1e-4)
        mass0=joint.sum(1);mass1=joint.sum(0)
        own_drop=1-float(mass0[mapping['p1']].sum());opp_drop=1-float(mass1[mapping['p2']].sum())
        joint_drop=1-float(joint[mapping['p1']][:,mapping['p2']].sum())
        claim=actions[3]-1;call=1-t[:,:,claim].double()
        assumed=d.double()*y.double();assumed/=assumed.sum(1,keepdim=True).clamp_min(1e-300)
        q_assumed=(assumed*call).sum(1);q_actual=(joint*call).sum(1)/mass0.clamp_min(1e-300)
        item=dict(index=r['index'],actions=actions,claims=[str(rules.claims[v-1]) if v else 'CALL' for v in actions],
            internal_discarded=float(mapping['discarded_mass'][0]),actual_discarded=joint_drop,actual_own_hand_discarded=own_drop,
            actual_opponent_hand_discarded=opp_drop,own_kept=len(mapping['p1']),opponent_kept=len(mapping['p2']),
            call_value_mae=float((mass0*(q_assumed-q_actual).abs()).sum()),
            call_value_assumed=float((mass0*q_assumed).sum()),call_value_actual=float((mass0*q_actual).sum()),
            p1_terminal_score=r['score'])
        rows.append(item);atomic_json(OUT/'handoff_failure_audit.json',rows);event(kind='handoff_failure_audit_row',**item)
    event(kind='handoff_failure_audit_complete',rows=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);main(p.parse_args())
