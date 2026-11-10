"""Deploy precision evaluation scheduling only; checkpoint training gracefully."""
from pathlib import Path
import subprocess,tarfile,hashlib
ROOT=Path(__file__).resolve().parents[1]
archive=ROOT/'artifacts/showdown_fork_precision.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
    for name in ('scripts/run_showdown_publication_loop.py','scripts/monitor_showdown_rotation.py','scripts/rescore_showdown_45_forks.py'):
        tar.add(ROOT/name,arcname=name)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15','-o','UserKnownHostsFile='+str(ROOT/'artifacts/showdown_hybrid45_setup/known_hosts')]
subprocess.run(['scp',*opts,'-P','28800',str(archive),'root@38.65.92.36:/tmp/showdown_fork_precision.tar.gz'],check=True)
code=r'''
import pathlib,subprocess,sys,tarfile,hashlib,shlex
repo=pathlib.Path('/root/liars_poker');p=pathlib.Path('/tmp/showdown_fork_precision.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[1]
matches=[]
for proc in pathlib.Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:a=(proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
    except (OSError,UnicodeError):continue
    if len(a)>2 and any(x.endswith('monitor_showdown_rotation.py') for x in a) and '--port' in a and a[a.index('--port')+1]=='18806':matches.append(a)
assert len(matches)==1
with tarfile.open(p) as tar:tar.extractall(repo,filter='data')
subprocess.run([sys.executable,'-m','py_compile','scripts/run_showdown_publication_loop.py','scripts/rescore_showdown_45_forks.py','scripts/monitor_showdown_rotation.py'],cwd=repo,check=True)
subprocess.run([sys.executable,'scripts/rescore_showdown_45_forks.py','--launch'],cwd=repo,check=True)
subprocess.run(['tmux','kill-session','-t','=showdown_hybrid45_monitor'],check=True)
cmd='cd '+str(repo)+' && '+shlex.join(matches[0])+' >> /tmp/dashboard_18806.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid45_monitor',cmd],check=True)
'''
subprocess.run(['ssh',*opts,'-p','28800','root@38.65.92.36',f'/venv/main/bin/python - {digest}'],input=code,text=True,check=True)
