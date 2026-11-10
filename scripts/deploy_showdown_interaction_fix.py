"""Deploy only dashboard files, preserving existing monitor launch arguments."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REMOTE = r'''
import os, pathlib, shlex, subprocess, sys, tarfile
port=sys.argv[1]
matches=[]
for d in pathlib.Path('/proc').iterdir():
    if not d.name.isdigit():continue
    try:args=(d/'cmdline').read_bytes().decode().strip('\0').split('\0')
    except (OSError,UnicodeError):continue
    if len(args)>2 and 'python' in args[0] and any(a.endswith('monitor_showdown_rotation.py') or a.endswith('monitor_showdown_four_meta.py') or a.endswith('showdown_meta_monitor_v2.py') for a in args) and '--port' in args and args[args.index('--port')+1]==port:matches.append(args)
assert len(matches)==1, matches
with tarfile.open('/tmp/showdown_interactions.tar.gz') as archive:archive.extractall('/root/liars_poker')
if port!='18807':
    session={'18805':'showdown_hybrid34_monitor','18806':'showdown_hybrid45_monitor'}[port]
    subprocess.run(['tmux','kill-session','-t',session],check=True)
    command='cd /root/liars_poker && '+shlex.join(matches[0])+' >> /tmp/dashboard_'+port+'.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,command],check=True)
print('Dashboard deployed',port,flush=True)
'''

def main():
    bundle = ROOT/'artifacts/dashboard_interactions/showdown_interactions.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        for name in ('liars_poker/eval/neural_run_monitor.py','scripts/monitor_showdown_rotation.py','visuals/showdown_meta_dashboard.html'):
            archive.add(ROOT/name,arcname=name)
    def deploy(item):
        port,host,sshport=item
        opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
        if port==18806:opts+=['-o','UserKnownHostsFile='+str(ROOT/'artifacts/showdown_hybrid45_setup/known_hosts')]
        subprocess.run(['scp',*opts,'-P',str(sshport),str(bundle),f'root@{host}:/tmp/showdown_interactions.tar.gz'],check=True,timeout=90)
        subprocess.run(['ssh',*opts,'-p',str(sshport),f'root@{host}',f'/venv/main/bin/python - {port}'],input=REMOTE,text=True,check=True,timeout=60)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(deploy,[(18805,'175.155.64.241',19239),(18806,'38.65.92.36',28800),(18807,'ssh3.vast.ai',29368)]))

if __name__=='__main__':main()
