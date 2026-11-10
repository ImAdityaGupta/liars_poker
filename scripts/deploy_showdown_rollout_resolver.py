"""Deploy a bounded rollout resolver benchmark/evaluation to paused 5090."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/showdown_rollout_resolver.py','scripts/run_showdown_rollout_resolver.py',
       'scripts/audit_showdown_rollout_budget.py','tests/test_showdown_rollout_resolver.py']


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluate',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--batch',type=int,default=131072);p.add_argument('--games',type=int,default=64)
    p.add_argument('--reps',type=int,default=2);p.add_argument('--updates',type=int,default=100)
    a=p.parse_args();archive=ROOT/'artifacts/showdown_rollout_resolver.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for name in FILES:f.add(ROOT/name,arcname=name)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_rollout_resolver.tar.gz'],check=True,timeout=90)
    extra=(f'--games {a.games} --benchmark-roots 0 --heldout-reps 0' if a.evaluate else '--benchmark-only --benchmark-roots 2 --heldout-reps 4')
    extra+=f' --batch {a.batch} --reps {a.reps} --updates {a.updates}'
    if a.audit:extra=''
    code=f'''
import pathlib,json,hashlib,tarfile,subprocess
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
p=pathlib.Path('/tmp/showdown_rollout_resolver.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha!r}
with tarfile.open(p) as a:a.extractall(repo,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_rollout_resolver.py','-q','-p','no:cacheprovider'],cwd=repo,check=True)
out=root/'rollout_resolver_20261102';out.mkdir(exist_ok=True)
script={'scripts/audit_showdown_rollout_budget.py' if a.audit else 'scripts/run_showdown_rollout_resolver.py'!r}
cmd=f'cd {{repo}} && /venv/main/bin/python -u {{script}} --root {{root}} --output {{out}} {extra} > {{out}}/{'audit.log' if a.audit else 'eval.log' if a.evaluate else 'benchmark.log'} 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_rollout_resolver',cmd],check=True)
print('Started one-intervention rollout resolver: '+{extra!r})
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,check=True,timeout=120)
if __name__=='__main__':main()
