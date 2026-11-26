"""Replace only the known dashboard process, leaving learning/evaluation alone."""
import argparse,os,signal,subprocess,sys,time,shlex
from pathlib import Path
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['A','B'],required=True);a=parser.parse_args()
    os.chdir('/root/liars_poker');port='18805' if a.arm=='A' else '18810';out=f'artifacts/pbs_strong_{a.arm}_20261112'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:argv=(proc/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if len(argv)>1 and Path(argv[0]).name.startswith('python') and 'monitor_pbs_depth_learning.py' in [Path(v).name for v in argv[1:] if v] and '--port' in argv:
            if argv[argv.index('--port')+1]==port:os.kill(int(proc.name),signal.SIGTERM)
    time.sleep(1)
    name=f'pbs_strong_{a.arm}_dashboard'
    subprocess.run(['tmux','kill-session','-t',name],capture_output=True)
    cmd=shlex.join([sys.executable,'-u','scripts/monitor_pbs_depth_learning.py','--out',out,'--port',port])+f' >> {out}/dashboard.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',os.getcwd(),cmd],check=True)
    print('Dashboard restarted on '+port)
