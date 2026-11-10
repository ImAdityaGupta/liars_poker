"""Queue bounded exact CFR and independent menu replay after the FP test."""
from pathlib import Path
import hashlib
import subprocess
import tarfile
ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/showdown_inner_backward.py','scripts/showdown_menu_replay.py',
       'scripts/run_showdown_exact_inner_cfr.py','scripts/evaluate_showdown_inner_menu.py',
       'tests/test_showdown_inner_backward.py','tests/test_showdown_fixed_target_backward.py']

def main():
    archive=ROOT/'artifacts/showdown_exact_inner.tar.gz'
    with tarfile.open(archive,'w:gz') as f:
        for name in FILES:f.add(ROOT/name,arcname=name)
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_exact_inner.tar.gz'],check=True,timeout=90)
    code=f'''
import pathlib,json,hashlib,tarfile,subprocess
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
p=pathlib.Path('/tmp/showdown_exact_inner.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha!r}
with tarfile.open(p) as a:a.extractall(repo,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_inner_backward.py','tests/test_showdown_fixed_target_backward.py','-q','--basetemp=/tmp/showdown_exact_inner_tests'],cwd=repo,check=True)
cmd=f'while tmux has-session -t =showdown_inner_backward 2>/dev/null; do sleep 5; done; cd {{repo}} && /venv/main/bin/python -u scripts/run_showdown_exact_inner_cfr.py --root {{root}} --updates 50 --batch 2048 > {{root}}/inner_backward_20261102/exact_cfr.log 2>&1 && /venv/main/bin/python -u scripts/evaluate_showdown_inner_menu.py --root {{root}} --iterations 50 --variant exact_cfr > {{root}}/inner_backward_20261102/menu_replay.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_exact_inner',cmd],check=True)
print('Started 50 exact CFR+ updates plus fresh own-D1 and full-menu replay.')
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,check=True,timeout=300)
if __name__=='__main__':main()
