"""Real-game mixed-evaluator gates before spending on production matches."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.control_pbs_frozen_matrix import ROOT,OUT
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_match_policies import Policies
from scripts.pbs_frozen_matches import evaluate,prepare_openings,iterate_draw
from scripts.pbs_pairwise_search_eval import opening_blocks
from scripts.pbs_sog_evaluation import play


def event(**kw):
    row=dict(utc=utc());row.update(kw);atomic(OUT/'validation_status.json',row);print(json.dumps(row),flush=True)


class ZeroControls:
    names=['zero']
    def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
        return torch.zeros((*probabilities.shape,1),device=joint.device,dtype=torch.float64)


class PublicRng:
    def __init__(self,us):self.us=iter(us)
    def random(self):return next(self.us)


@torch.no_grad()
def run():
    began=time.perf_counter();policies=Policies(event);d,t=policies.d,policies.t;k=t.shape[-1]
    reports=[]
    tasks=[dict(left='C2',right='H152',seat=s,index=0,seed=26112601+s) for s in (0,1)]
    got=[];evaluate(tasks,policies,d,t,ZeroControls(),got.append,event)
    for task in tasks:
        players=[policies['C2'][0],policies['H152'][1]] if task['seat']==0 else [policies['H152'][0],policies['C2'][1]]
        us=np.random.default_rng(task['seed']).random((k+1,2))
        old=play(d,t,players,PublicRng(us[:,0]),tracked=task['seat'])
        new=next(r for r in got if r['seat']==task['seat'])
        assert old['actions']==new['actions']
        assert abs(old['score']-new['score'])<2e-8
        reports.append(dict(check='scalar_vs_batched_real_game',seat=task['seat'],error=abs(old['score']-new['score']),plies=new['plies']))
    legacy=policies.legacy(smoke=True)
    tasks=[dict(left='C2',right='A011',seat=s,index=i,seed=26112621+s*100+i) for i in range(2) for s in (0,1)]
    us=np.stack([np.random.default_rng(r['seed']).random((k+1,2)) for r in tasks])
    new=prepare_openings(tasks,us,legacy,policies,event)
    draws=torch.tensor([iterate_draw(u[0,1],legacy.budget(-1,4096)) for u in us],device=d.device)
    root=opening_blocks(legacy,draws,[0]*len(tasks),4096,lambda **kw:event(stage='old_root_pass',**kw))
    prefixes=[]
    for acts in new['prefixes']:
        h=0
        for a in acts:
            if not a:break
            h|=1<<(a-1)
        prefixes.append(h if len(acts)==2 and acts[-1] else 0)
    tail=opening_blocks(legacy,draws,prefixes,4096,lambda **kw:event(stage='old_suffix_pass',**kw))
    comparisons=0
    for i,block in enumerate(new['blocks']):
        expected={**root[i].records,**(tail[i].records if prefixes[i] else {})}
        for history,(cols,p,b) in block.records.items():
            cc,pp,bb=expected[history];assert np.array_equal(cols,cc)
            torch.testing.assert_close(p,pp,rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(b,bb,rtol=2e-5,atol=2e-6);comparisons+=1
    reports.append(dict(check='one_pass_vs_two_pass_private_block',rows=comparisons,updates=legacy.budget(-1,4096)))
    got=[];evaluate(tasks,policies,d,t,ZeroControls(),got.append,event,legacy=legacy,prepared=new)
    assert len(got)==len(tasks)
    reports.append(dict(check='private_block_complete_games',games=len(got),max_plies=max(r['plies'] for r in got)))
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    hybrid_tasks=[dict(left='H152',right='H152',seat=s,index=i,seed=26112641+s*100+i) for i in range(2) for s in (0,1)]
    before=[];evaluate(hybrid_tasks,policies,d,t,ZeroControls(),before.append,event)
    controls=HybridRolloutControls(policies.hybrid,t,counts=(256,1024),seed=123456,inference_rows=65536)
    after=[];evaluate(hybrid_tasks,policies,d,t,controls,after.append,event)
    for a in before:
        b=next(r for r in after if r['seed']==a['seed'])
        assert a['actions']==b['actions'] and abs(a['score']-b['score'])<1e-12
    reports.append(dict(check='controls_do_not_change_play',games=len(after),control_stats=controls.stats()))
    result=dict(passed=True,utc=utc(),reports=reports,seconds=time.perf_counter()-began,
        peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic(OUT/'smoke.json',result);event(stage='validation_complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--finish-report',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.finish_report:
        result=json.loads((OUT/'smoke.json').read_text());assert result['passed']
        event(stage='validation_complete',**result)
    elif a.launch:
        with (OUT/'validation.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.validate_pbs_frozen_matrix'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'validation_worker.json',dict(pid=child.pid,utc=utc()));print(child.pid)
    else:
        try:run()
        except BaseException:
            event(stage='validation_failed',error=traceback.format_exc());raise
