"""How much can an exact conditional solve depend on its root beliefs?

Scoring-joint factors are used only for OFFLINE certificates. Policies for
comparison are built from the original model PBS; no claim of deployability
for the hindsight oracle using known attacker action likelihoods.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_belief_audit import factor_scoring_joint
from scripts.pbs_call_depth import CallTree
from scripts.pbs_terminal_memory import solve_terminal_reference,terminal_certificate
from scripts.run_pbs_tail_oracle_study import scalar_score
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_belief_tail_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v);print(json.dumps(v),flush=True)


@torch.no_grad()
def run():
    d,t,c=setup();results=[]
    rows=torch.load('artifacts/pbs_handoff_beliefs_20261118/offline_scoring_panel.pt',map_location='cpu',weights_only=False)
    rows=[r for r in rows if 8<=68-r['last']<=13]
    for i,r in enumerate(rows):
        last=r['last'];x,y=(r[k].to(d.device) for k in ('x','y'))
        xx,yy,error=factor_scoring_joint(d,r['scoring_joint'].to(d.device))
        xx,yy=xx.float(),yy.float()
        tree=CallTree(d,t,last,0,depth=70-last)
        event(kind='model_belief_reference',root=i,last=last)
        p,model=solve_terminal_reference(tree,x,y,2048,log=lambda **kw:event(root=i,**kw))
        actual=terminal_certificate(tree,p,xx,yy)
        del p;gc.collect();torch.cuda.empty_cache()
        event(kind='hindsight_reference',root=i,last=last)
        p,hindsight=solve_terminal_reference(tree,xx,yy,2048,log=lambda **kw:event(root=i,**kw))
        record=dict(root=i,seat=r['seat'],game=r['game'],history=r['history'],last=last,
            factor_error=error,model_belief_score=scalar_score(model),
            same_policy_actual_belief_score=scalar_score(actual),hindsight_score=scalar_score(hindsight))
        results.append(record);atomic_json(OUT/'results.json',results);event(kind='root_complete',**record)
        del p,tree;gc.collect();torch.cuda.empty_cache()
    event(kind='complete',roots=len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            run()
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
