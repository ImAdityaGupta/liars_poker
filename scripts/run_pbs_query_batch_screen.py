"""Batch only the approximate attacker model; never alter the actual defender."""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_ragged_reply import ShortReplySuffix
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs_refined_attacker import RefinedAttack
from scripts.pbs_matrix_extension import prepare_legacy
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db,read,event,attacker_reach
from scripts.run_pbs30 import atomic_json


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    d,t,c=setup();prepare_legacy();hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True;tag='A011';out=[]
    topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
    fallback=BlockD1(SurrogatePopulation(d,t,ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64),0,topo,mean))
    beliefs=torch.load(OUT/'A011_sparse_construction_beliefs.pt',map_location='cpu',weights_only=False)
    old=json.loads((OUT/'particle_refinement.json').read_text());histories=list(dict.fromkeys(int(r['history']) for r in old));db=open_db(tag,0)
    # Once carried beliefs are correct, check whether cheaper iteration budgets
    # work; the earlier low-budget screen used the wrong single mean belief.
    cases=([(h,8,u) for h in histories for u in (64,256)]+[(h,8,0) for h in histories[1:]]) if a.confirm else [(histories[0],b,0) for b in (2,4,8)]
    for h,batch,updates in cases:
        q=read(db,'decision',h)[1];reach=read(db,'behavior',h)[0]
        w=(d.double().cpu().numpy()*reach[None]).sum(1)*attacker_reach(db,h,0,len(d));w/=w.sum()
        attack=RefinedAttack(fallback,tag,c,top=4,updates=updates,beliefs=beliefs,query_batch=batch,log=event)
        chosen=attack.choices([h])[0];loss=q.max(1)-q[np.arange(len(d)),chosen];mask=np.isfinite(attack.q[h])
        r=dict(target=tag,history=str(h),query_updates=updates,refined_loss=float(w@loss),agreement=float(w@(loss<1e-6)),
            max_candidate_q_error=float(np.abs(q[mask]-attack.q[h][mask]).max()),
            **{k:v for k,v in attack.records[-1].items() if k not in ('history','choices_by_hand')})
        out.append(r);atomic_json(OUT/('query_batch_confirm.json' if a.confirm else 'query_batch_screen.json'),out);event(kind='query_batch_screen_result',**r)
        del attack;gc.collect();torch.cuda.empty_cache()
    db.close();event(kind='query_batch_screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--confirm',action='store_true');main(p.parse_args())
