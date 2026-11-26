"""Small retry supervisor; checkpoints and PAUSE belong to the learner."""
import sys,time,subprocess,argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--arm',required=True)
    p.add_argument('--opponent',required=True);p.add_argument('--coefficients',required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--strong',action='store_true')
    p.add_argument('--verify-resume',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    queued=out/'queued_all_nodes_evaluation.json'
    if queued.exists():
        request=json.loads(queued.read_text())
        assert a.arm=='A' and request['kind']=='all_nodes_budget_evaluation'
        followup=Path(request['out']);followup.mkdir(parents=True,exist_ok=True)
        with (followup/'run.log').open('ab') as f:
            done=subprocess.run([sys.executable,'-u','scripts/run_pbs_all_nodes_budget_eval.py',
                '--after',request['after'],'--out',str(followup)],stdout=f,stderr=f)
        (followup/'queue_exit.json').write_text(json.dumps(dict(returncode=done.returncode,training_will_resume=True)))
        # Transient queue token; manifests/results and all policy artifacts remain.
        queued.unlink()
    cmd=[sys.executable,'-u','scripts/run_pbs_depth_learning.py','--out',a.out,'--arm',a.arm,'--opponent',a.opponent,'--coefficients',a.coefficients]
    if a.strong:cmd+=['--strong','--seed','8111217','--eval-seed','9111217']
    if a.smoke:cmd+=['--smoke','--episodes','256' if a.strong else '64','--updates','32','--opening-updates','32','--deep-updates','32','--eval-updates','32']
    if a.verify_resume:cmd+=['--verify-resume']
    for attempt in range(4):
        if (out/'PAUSE').exists():return
        with (out/'train.log').open('ab') as f:r=subprocess.run(cmd,stdout=f,stderr=f)
        if r.returncode==0:return
        if attempt<3:time.sleep(30)
    raise RuntimeError('Four learner failures; stopped to prevent a restart loop')

if __name__=='__main__':main()
