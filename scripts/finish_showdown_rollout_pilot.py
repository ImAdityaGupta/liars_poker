"""Collect compact pilot results and restore the production queues."""
from pathlib import Path
import json
import subprocess


def main():
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    code='''
import pathlib,json,subprocess,fcntl,time
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
out=root/'rollout_resolver_20261102'
result={name:json.loads((out/(name+'.json')).read_text()) for name in ('summary','benchmark','budget_audit','policy_config')}
assert len(result['budget_audit'])==12
assert set(result['summary']['scores'])=={'0.25','1.0'}
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
locks=[(root/'rotation_owner.lock').open('a'),(root/'owner.lock').open('a'),(root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a')]
for lock in locks:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for name in ('PAUSE_LONG_SOLVE','PAUSE_MORE_META'):(root/name).unlink(missing_ok=True)
for lock in locks:lock.close()
res=subprocess.run(['/venv/main/bin/python','scripts/resume_showdown_after_backward.py'],cwd=repo,check=True,capture_output=True,text=True)
result['resume_output']=res.stdout
(out/'production_resume.json').write_text(json.dumps({'resumed':time.time(),'promoted_pilot':False},indent=2))
time.sleep(5)
result['production_rotation']=json.loads((root/'rotation.json').read_text())
print(json.dumps(result))
'''
    r=subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,capture_output=True,timeout=60)
    if r.returncode:
        print(r.stderr)
        r.check_returncode()
    data=json.loads(r.stdout)
    target=Path(__file__).resolve().parents[1]/'docs/data/showdown_rollout_resolver_20261102.json'
    target.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':main()
