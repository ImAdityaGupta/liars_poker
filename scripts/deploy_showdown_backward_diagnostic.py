"""Launch the paired fixed-target diagnostic on the safely paused meta GPU."""
from pathlib import Path
import hashlib
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['scripts/showdown_fixed_target_backward.py','scripts/run_showdown_fixed_target_backward.py',
       'tests/test_showdown_fixed_target_backward.py']


def main():
    archive=ROOT/'artifacts/showdown_backward_diagnostic.tar.gz'
    with tarfile.open(archive,'w:gz') as out:
        for name in FILES:out.add(ROOT/name,arcname=name)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_backward_diagnostic.tar.gz'],check=True,timeout=90)
    remote=f'''
import json,hashlib,pathlib,tarfile,subprocess
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_2v5_meta_20261031'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
p=pathlib.Path('/tmp/showdown_backward_diagnostic.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}
with tarfile.open(p) as a:a.extractall(repo,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_fixed_target_backward.py','-q','--basetemp=/tmp/showdown_backward_tests'],cwd=repo,check=True)
out=root/'fixed_target_backward_20261102/p1_03';out.mkdir(parents=True,exist_ok=True)
cmd=f'cd {{repo}} && /venv/main/bin/python -u scripts/run_showdown_fixed_target_backward.py --root {{root}} --output {{out}} --games 1048576 --batch 8192 >> {{out}}/run.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_backward_diagnostic',cmd],check=True)
print('Fresh paired diagnostic launched: 1,048,576 games per attacker',flush=True)
'''
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=remote,text=True,check=True,timeout=180)


if __name__=='__main__':main()
