"""Verify bounded pilot completion and restore its paused production queues."""
from pathlib import Path
import subprocess


def main():
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    code='''
import pathlib,json,subprocess,fcntl,time
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
out=root/'belief_search_zero_sum_20261102'
summary=json.loads((out/'summary.json').read_text())
assert set(summary['fresh_d1'])=={'0','1'} and all('win' in z for z in summary['fresh_d1'].values())
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
locks=[(root/'rotation_owner.lock').open('a'),(root/'owner.lock').open('a'),(root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a')]
for lock in locks:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for name in ('PAUSE_LONG_SOLVE','PAUSE_MORE_META'):(root/name).unlink(missing_ok=True)
for lock in locks:lock.close()
subprocess.run(['/venv/main/bin/python','scripts/resume_showdown_after_backward.py'],cwd=repo,check=True)
(out/'production_resume.json').write_text(json.dumps({'resumed':time.time(),'promoted_pilot':False},indent=2))
time.sleep(5)
print((root/'rotation.json').read_text())
print((root/'status.json').read_text())
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,check=True,timeout=60)
if __name__=='__main__':main()
