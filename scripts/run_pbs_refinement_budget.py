"""Separate query budget error from hidden-belief approximation, on saved Qs.

This diagnostic never reads scoring states. Eight construction particles are
reused only when all shortlisted public queries have their saved inputs.
"""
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
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True;out=[]
    audit=json.loads((OUT/'short_model_T64_audit.json').read_text())['rows']
    for tag in a.tags.split(','):
        topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
        suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
        fallback=BlockD1(SurrogatePopulation(d,t,suffix,0,topo,mean))
        inputs=torch.load(SOURCE/'preserved_openings'/tag/'query_inputs.pt',map_location='cpu',weights_only=False)
        lookup={(int(r['root']),r['particle']):r for r in inputs if r['seat']==0}
        db=open_db(tag,0)
        rows=sorted([r for r in audit if r['target']==tag and r['ply']==3],key=lambda r:-r.get('reachable_q_loss',0))[:a.histories]
        for row in rows:
            h=int(row['history']);fallback.choices([h]);q=read(db,'decision',h)[1]
            reach=read(db,'behavior',h)[0];support=attacker_reach(db,h,0,len(d))
            w=(d.double().cpu().numpy()*reach[None]).sum(1)*support;w/=w.sum()
            options=np.unique(np.argsort(fallback.q[h][support.astype(bool)],axis=1)[:,-4:])
            roots=[h|(1<<(int(col)-1)) for col in options if col>0 and col<69]
            roots=[r for r in roots if topo.route(0,r)[2]==r]
            available=all((root,i) in lookup for root in roots for i in range(8))
            settings=[('final_opening',256),('final_opening',0)]
            if available:settings.append(('eight_particles',0))
            for belief,updates in settings:
                attack=RefinedAttack(fallback,tag,c,top=4,updates=updates,log=event,beliefs=lookup if belief=='eight_particles' else None)
                chosen=attack.choices([h])[0];loss=q.max(1)-q[np.arange(len(d)),chosen]
                result=dict(target=tag,history=str(h),belief=belief,updates=updates or 'canonical',
                    coarse_loss=row['reachable_q_loss'],refined_loss=float(w@loss),agreement=float(w@(loss<1e-6)),
                    particle_inputs_available=available,**{k:v for k,v in attack.records[-1].items() if k!='history'})
                out.append(result);atomic_json(OUT/'refinement_budget.json',out);event(kind='refinement_budget_result',**result)
                del attack;gc.collect();torch.cuda.empty_cache()
        db.close();del inputs,lookup,fallback,suffix,mean,topo,meta;gc.collect();torch.cuda.empty_cache()
    event(kind='refinement_budget_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='A011,HALF0,GSG');p.add_argument('--histories',type=int,default=1)
    p.add_argument('--wait-pid',type=int);main(p.parse_args())
