"""VM-side bounded deployment actions for the approved two depth learners."""
import argparse,json,os,signal,subprocess,sys,shlex,time
from pathlib import Path

def main(a):
    root=Path('/root/liars_poker');os.chdir(root)
    opponent=('artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i/average_policy'
        if a.arm=='A' else 'artifacts/pbs55_20261105/reference74k_import/average_policy')
    assert Path(opponent).exists(),opponent
    out=Path(f'artifacts/pbs_depth_{a.arm}_20261111');smoke=Path(f'artifacts/pbs_depth_{a.arm}_smoke_20261111')
    common=['--arm',a.arm,'--opponent',opponent,'--coefficients','artifacts/pbs_depth_coefficients.json']
    def start(name,argv,log):
        exists=subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode==0
        if exists:raise RuntimeError('Session already exists: '+name)
        Path(log).parent.mkdir(exist_ok=True,parents=True)
        command=shlex.join(argv)+' >> '+shlex.quote(str(log))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(root),command],check=True)
        print(json.dumps(dict(session=name,command=argv,log=str(log))),flush=True)
    if a.action=='probe':
        start('pbs_selective_probe',[sys.executable,'-u','scripts/probe_pbs_selective_gpu.py','--opponent',opponent],
            'artifacts/pbs_depth_B_validation_20261111/probe.log');return
    if a.action=='high':
        start('pbs_selective_high_logged',[sys.executable,'-u','scripts/probe_pbs_selective_gpu.py','--opponent',opponent,
            '--high','--out','artifacts/pbs_depth_B_validation_20261111/high_later'],
            'artifacts/pbs_depth_B_validation_20261111/high_later/probe.log');return
    if a.action=='smoke':
        start(f'pbs_depth_{a.arm}_smoke_final',[sys.executable,'scripts/launch_pbs_depth_learning.py','--out',str(smoke),*common,'--smoke'],smoke/'supervisor.log');return
    assert json.loads((smoke/'status.json').read_text())['kind']=='smoke_complete'
    if a.arm=='B':assert json.loads(Path('artifacts/pbs_depth_B_validation_20261111/complete.json').read_text())['passed']
    # Old learners remain paused. Replace only these known dashboard services.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:argv=(proc/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if len(argv)>1 and Path(argv[0]).name.startswith('python') and Path(argv[1]).name in (
            'monitor_pbs_representations.py' if a.arm=='A' else 'monitor_pbs_seat_dual.py',):
            os.kill(int(proc.name),signal.SIGTERM)
    start(f'pbs_depth_{a.arm}',[sys.executable,'scripts/launch_pbs_depth_learning.py','--out',str(out),*common],out/'supervisor.log')
    start(f'pbs_depth_{a.arm}_dashboard',[sys.executable,'scripts/monitor_pbs_depth_learning.py','--out',str(out),'--port',str(18805 if a.arm=='A' else 18810)],out/'dashboard.log')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--action',choices=['probe','high','smoke','launch'],required=True);main(p.parse_args())
