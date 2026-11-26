"""Calibrate shortlisted full-budget queries with 2/4/8 carried beliefs."""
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
    assert json.loads((OUT/'sparse_belief_gate.json').read_text())['passed']
    d,t,c=setup();prepare_legacy();hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True;out=[];tag='A011'
    topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
    suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
    fallback=BlockD1(SurrogatePopulation(d,t,suffix,0,topo,mean))
    beliefs=torch.load(OUT/'A011_sparse_construction_beliefs.pt',map_location='cpu',weights_only=False)
    audit=json.loads((OUT/'short_model_T64_audit.json').read_text())['rows'];db=open_db(tag,0)
    rows=sorted([r for r in audit if r['target']==tag and r['ply']==3],key=lambda r:-r.get('reachable_q_loss',0))[:a.histories]
    for j,row in enumerate(rows):
        h=int(row['history']);q=read(db,'decision',h)[1];reach=read(db,'behavior',h)[0]
        w=(d.double().cpu().numpy()*reach[None]).sum(1)*attacker_reach(db,h,0,len(d));w/=w.sum()
        for count in ([2,4,8] if j==0 else [4]):
            attack=RefinedAttack(fallback,tag,c,top=4,updates=0,beliefs=beliefs,particle_ids=range(0,8,8//count),log=event)
            chosen=attack.choices([h])[0];loss=q.max(1)-q[np.arange(len(d)),chosen]
            mask=np.isfinite(attack.q[h]);qerror=float(np.abs(q[mask]-attack.q[h][mask]).max())
            r=dict(target=tag,history=str(h),particles=count,coarse_loss=row['reachable_q_loss'],
                refined_loss=float(w@loss),agreement=float(w@(loss<1e-6)),max_candidate_q_error=qerror,
                **{k:v for k,v in attack.records[-1].items() if k not in ('history','particles')})
            out.append(r);atomic_json(OUT/'particle_refinement.json',out);event(kind='particle_refinement_result',**r)
            del attack;gc.collect();torch.cuda.empty_cache()
    db.close();event(kind='particle_refinement_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--histories',type=int,default=3);main(p.parse_args())
