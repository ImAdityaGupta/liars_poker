"""Deploy only the isolated belief-search pilot; production remains resumable."""
from pathlib import Path
import hashlib
import subprocess
import tarfile
import argparse
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/showdown_belief_search.py','scripts/run_showdown_belief_pilot.py',
       'scripts/evaluate_showdown_belief_pilot.py','tests/test_showdown_belief_search.py']


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluate',action='store_true')
    p.add_argument('--zero-sum',action='store_true');args=p.parse_args()
    archive=ROOT/'artifacts/showdown_belief_pilot.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    with tarfile.open(archive,'w:gz') as f:
        for name in FILES:f.add(ROOT/name,arcname=name)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_belief_pilot.tar.gz'],check=True,timeout=90)
    code=f'''
import pathlib,json,hashlib,tarfile,subprocess
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
p=pathlib.Path('/tmp/showdown_belief_pilot.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha!r}
with tarfile.open(p) as a:a.extractall(repo,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_belief_search.py','-q','-p','no:cacheprovider'],cwd=repo,check=True)
out=root/{'belief_search_zero_sum_20261102' if args.zero_sum else 'belief_search_20261102'!r};out.mkdir(exist_ok=True)
script={'scripts/evaluate_showdown_belief_pilot.py' if args.evaluate else 'scripts/run_showdown_belief_pilot.py'!r}
extra={'--games 64 --policies bootstrap' if args.evaluate else '--seconds 300'+(' --zero-sum' if args.zero_sum else '')!r}
log={'bootstrap_eval.log' if args.evaluate else 'run.log'!r}
cmd=f'cd {{repo}} && /venv/main/bin/python -u {{script}} --root {{root}} --output {{out}} {{extra}} > {{out}}/{{log}} 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_belief_pilot',cmd],check=True)
print('Started isolated 300-second search/value-training pilot; bootstrap, timing and fresh-D1 follow separately.')
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,check=True,timeout=120)
if __name__=='__main__':main()
