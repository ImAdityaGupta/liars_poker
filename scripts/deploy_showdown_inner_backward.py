"""Deploy isolated inner-solver tests to the paused continuation GPU."""
from pathlib import Path
import hashlib
import subprocess
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/showdown_inner_backward.py','scripts/run_showdown_inner_backward.py','tests/test_showdown_inner_backward.py']

def main():
    archive=ROOT/'artifacts/showdown_inner_backward.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for name in FILES:f.add(ROOT/name,arcname=name)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_inner_backward.tar.gz'],check=True,timeout=90)
    code=f'''
import pathlib,json,hashlib,tarfile,subprocess
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
p=pathlib.Path('/tmp/showdown_inner_backward.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha!r}
with tarfile.open(p) as a:a.extractall(repo,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_inner_backward.py','-q','--basetemp=/tmp/showdown_inner_tests'],cwd=repo,check=True)
out=root/'inner_backward_20261102';out.mkdir(exist_ok=True)
cmd=f'cd {{repo}} && /venv/main/bin/python -u scripts/run_showdown_inner_backward.py --root {{root}} --menu full --iterations 30 --batch 512 > {{out}}/run.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_inner_backward',cmd],check=True)
print('Started isolated full-menu inner solver, 30 response/average rounds.')
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,check=True,timeout=300)
if __name__=='__main__':main()
