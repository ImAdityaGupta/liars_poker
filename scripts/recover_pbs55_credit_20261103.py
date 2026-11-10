"""Inspect and resume only the two authorized experiments after a credit stop."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker')

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def main(role):
    os.chdir(ROOT)
    processes=subprocess.check_output(['ps','-eo','pid,args'],text=True)
    result=dict(time=time.time(),role=role,free_gib=shutil.disk_usage(ROOT).free/2**30)
    if role=='55':
        root=ROOT/'artifacts/showdown_rank6_hybrid34_20261029'
        run=root/'5v5-hybrid'
        result.update(summary=read(run/'summary.json'),publication=read(run/'publication_loop.json'))
        scores=[read(p) for p in (run/'sampled_evaluation').glob('*/summary.json')]
        result['scores']=sorted(scores,key=lambda r:r.get('iteration',0))
        active=json.loads((root/'active_allocations.json').read_text())['allocations']
        assert active==['5v5-hybrid'], active
        if 'scripts/run_showdown_publication_loop.py' in processes or 'scripts/run_showdown_rotation.py' in processes:
            result['action']='already_running'
        elif result['free_gib']<=15:
            result['action']='blocked_disk_guard'
        else:
            launch=subprocess.run([sys.executable,'scripts/resume_showdown_after_credit_stop.py','35'],capture_output=True,text=True)
            result.update(action='launched' if launch.returncode==0 else 'launch_failed',launch_output=launch.stdout,launch_error=launch.stderr)
    else:
        root=ROOT/'artifacts/pbs18_20261103/iterative'
        result.update(status=read(root/'status.json'),overnight=read(root/'overnight_status.json'))
        result['rounds']=[]
        for p in sorted(root.glob('round[0-9][0-9]')):
            scores=read(p/'evaluation.json')
            result['rounds'].append(dict(round=p.name,metrics=read(p/'model.json'),
                evaluation=scores[-1] if scores else None,complete=(p/'evaluation_complete.pt').exists()))
        result['strong_search']=read(root/'search256/round03/evaluation.json')
        result['log_tail']=(root/'run.log').read_text(errors='replace')[-5000:]
        base_done=(root/'round03/evaluation_complete.pt').exists()
        if 'scripts/run_pbs18_iterative.py' in processes or 'scripts/queue_pbs18_overnight.py' in processes:
            result['action']='already_running'
        elif result['status'].get('kind')=='failed' or result['overnight'].get('kind')=='failed':
            result['action']='needs_failure_diagnosis'
        elif result['overnight'].get('kind') in ('window_finished','round_limit_reached'):
            result['action']='schedule_already_finished'
        else:
            plan=read(root/'overnight_plan.json')
            last=max(result['status'].get('time',0),result['overnight'].get('time',0))
            remaining=max(0,plan['deadline']-last)
            if remaining and last:
                # Restore the portion of the authorized window lost to the outage.
                backup=root/f'overnight_plan_before_credit_resume_{int(time.time())}.json'
                backup.write_text(json.dumps(plan,indent=2))
                plan.update(deadline=time.time()+remaining,credit_resume_time=time.time(),remaining_at_stop_seconds=remaining)
                temp=root/'overnight_plan.json.tmp';temp.write_text(json.dumps(plan,indent=2));temp.replace(root/'overnight_plan.json')
                result['resumed_plan']=plan
            command='bash scripts/start_pbs18_overnight.sh'
            if not base_done:
                command='bash scripts/start_pbs18_iterative.sh && '+command
            # Serial shell ordering lets the original process release its GPU lock.
            launch=subprocess.run(['tmux','new-session','-d','-s','pbs18_credit_resume_20261103',command],capture_output=True,text=True)
            result.update(action='launched' if launch.returncode==0 else 'launch_failed',launch_error=launch.stderr)
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['55','pbs']);main(p.parse_args().role)
