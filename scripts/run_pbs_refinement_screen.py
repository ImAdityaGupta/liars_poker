import os,sys,json,time,gc,argparse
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
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True;out=[]
    audit=json.loads((OUT/'short_model_T64_audit.json').read_text())['rows']
    for tag in a.tags.split(','):
        topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
        suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
        pop=SurrogatePopulation(d,t,suffix,0,topo,mean);fallback=BlockD1(pop)
        attack=RefinedAttack(fallback,tag,c,top=4,updates=a.updates,log=event);db=open_db(tag,0)
        # Audit where the coarse model actually loses value; these are
        # diagnostics, not an unbiased distributional strength estimate.
        rows=sorted([r for r in audit if r['target']==tag and r['ply']==3],key=lambda r:-r.get('reachable_q_loss',0))[:a.histories]
        for row in rows:
            h=int(row['history']);chosen=attack.choices([h])[0];q=read(db,'decision',h)[1]
            reach=read(db,'behavior',h)[0];w=(d.double().cpu().numpy()*reach[None]).sum(1)*attacker_reach(db,h,0,len(d));w/=w.sum()
            loss=q.max(1)-q[np.arange(len(d)),chosen]
            record=dict(target=tag,history=str(h),coarse_loss=row['reachable_q_loss'],refined_loss=float(w@loss),
                agreement=float(w@(loss<1e-6)),**{k:v for k,v in attack.records[-1].items() if k!='history'})
            out.append(record);atomic_json(OUT/'refinement_screen.json',out);event(kind='refinement_screen_result',**record)
        db.close();del attack,fallback,pop,suffix,mean,topo,meta;gc.collect();torch.cuda.empty_cache()
    event(kind='refinement_screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='GSG,A011,HALF0');p.add_argument('--histories',type=int,default=1)
    p.add_argument('--updates',type=int,default=64);p.add_argument('--wait-pid',type=int);main(p.parse_args())
