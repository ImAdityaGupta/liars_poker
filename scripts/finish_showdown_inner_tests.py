"""Verify bounded diagnostic completion and restore the prior production queue."""
from pathlib import Path
import subprocess


def main():
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15','-p','29368','root@ssh3.vast.ai']
    code='''
import pathlib,json,subprocess,fcntl
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
for name in ('exact_cfr','warm_cfr'):
 p=root/'inner_backward_20261102'/name
 assert json.loads((p/'progress.json').read_text())['stage']=='complete'
 assert all(s['games']==1048576 for s in json.loads((p/'menu_replay.json').read_text())['scores'])
for name in ('showdown_inner_backward','showdown_exact_inner','showdown_warm_inner'):
 assert subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode!=0
with (root/'rotation_owner.lock').open('a') as a,(root/'owner.lock').open('a') as b:
 for lock in (a,b):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
subprocess.run(['/venv/main/bin/python','scripts/resume_showdown_after_backward.py'],cwd=repo,check=True)
print('All bounded tests complete; original production main and follow-up queues restored.')
'''
    subprocess.run(['ssh',*opts,'/venv/main/bin/python -'],input=code,text=True,check=True,timeout=60)
if __name__=='__main__':main()
