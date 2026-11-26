"""Validate and queue one finite frozen-policy evaluation on the current VM."""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',required=True)
    parser.add_argument('--session',required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    plan=json.loads((root/args.plan).read_text())
    assert (root/plan['training_pause']).exists()
    assert not subprocess.run(['tmux','has-session','-t',args.session],capture_output=True).returncode==0,'Session already exists'
    subprocess.run([sys.executable,'scripts/run_pbs_fixed_snapshot_eval.py','--plan',args.plan,'--check-only'],cwd=root,check=True)
    queue_path=root/plan['after']/'fixed_snapshot_queue.json'
    queue=json.loads(queue_path.read_text()) if queue_path.exists() else {'jobs':[]}
    queue['jobs']=[job for job in queue['jobs'] if job['out']!=plan['out']]+[plan]
    temporary=queue_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(queue,indent=2)+'\n')
    temporary.replace(queue_path)
    command=shlex.join([sys.executable,'-u','scripts/run_pbs_fixed_snapshot_eval.py','--plan',args.plan])
    command+=' >> '+shlex.quote(str(root/plan['out']/'runner.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',args.session,'-c',str(root),command],check=True)
    print(json.dumps({'session':args.session,'out':plan['out'],'trajectories_per_seat':plan.get('confirmation_games_per_seat',512)}))


if __name__=='__main__':main()
