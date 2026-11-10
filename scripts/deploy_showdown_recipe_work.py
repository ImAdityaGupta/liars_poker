"""Deploy only the requested recipe setup or CFR audit files to their VM."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('role',choices=['forks','audit']);a=p.parse_args()
if a.role=='forks':
    host,port='38.65.92.36',28800
    files=['scripts/run_showdown_rotation.py','scripts/setup_showdown_45_forks.py','scripts/run_cfr_plus_69_sparse_adaptive.py']
else:
    host,port='ssh3.vast.ai',29368
    files=['scripts/showdown_four_meta_core.py','scripts/run_showdown_four_meta.py','scripts/audit_showdown_cfr_speed.py','tests/test_showdown_selected_leaf.py','tests/test_showdown_four_meta.py']
archive=ROOT/f'artifacts/showdown_recipe_{a.role}.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    for name in files:tar.add(ROOT/name,arcname=name)
sha=hashlib.sha256(archive.read_bytes()).hexdigest()
opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
if a.role=='forks':opts+=['-o','UserKnownHostsFile='+str(ROOT/'artifacts/showdown_hybrid45_setup/known_hosts')]
subprocess.run(['scp',*opts,'-P',str(port),str(archive),f'root@{host}:/tmp/{archive.name}'],check=True)
code=f'''
import tarfile,hashlib,pathlib,subprocess,json
repo=pathlib.Path('/root/liars_poker');p=pathlib.Path('/tmp/{archive.name}')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha!r}
root=repo/'artifacts/{'showdown_rank6_hybrid45_20261031' if a.role=='forks' else 'showdown_2v5_meta_20261031'}'
assert json.loads((root/'rotation.json').read_text())['stage']=='paused'
with tarfile.open(p) as tar:tar.extractall(repo,filter='data')
'''
if a.role=='forks':code+="subprocess.run(['/venv/main/bin/python','scripts/setup_showdown_45_forks.py'],cwd=repo,check=True)\n"
else:code+='''
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_showdown_selected_leaf.py','tests/test_showdown_four_meta.py','-q','-p','no:cacheprovider'],cwd=repo,check=True)
out=root/'cfr_speed_20261102';out.mkdir(exist_ok=True)
cmd=f'cd {repo} && /venv/main/bin/python -u scripts/audit_showdown_cfr_speed.py --root {root} > {out}/audit.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_cfr_audit',cmd],check=True)
print('Started disposable CFR speed audit')
'''
subprocess.run(['ssh',*opts,'-p',str(port),'root@'+host,'/venv/main/bin/python -'],input=code,text=True,check=True,timeout=180)
