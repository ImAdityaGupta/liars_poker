"""Deploy the approved indefinite stronger-target experiments after finite gates."""
import argparse,json,os,shlex,signal,subprocess,sys,time
from pathlib import Path


def main(a):
    root=Path('/root/liars_poker');os.chdir(root)
    out=Path(f'artifacts/pbs_strong_{a.arm}_20261112')
    smoke=Path(f'artifacts/pbs_strong_{a.arm}_smoke_20261112')
    reference=('artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00152000i/average_policy'
        if a.arm=='A' else 'artifacts/reference_hybrid152k/average_policy')
    assert Path(reference).is_dir()
    assert (Path(f'artifacts/pbs_depth_{a.arm}_20261111')/'PAUSE').exists()
    common=['--arm',a.arm,'--opponent',reference,'--coefficients','artifacts/pbs_depth_coefficients.json','--strong']
    def start(name,argv,log):
        assert subprocess.run(['tmux','has-session','-t',name],capture_output=True).returncode!=0,name
        Path(log).parent.mkdir(exist_ok=True,parents=True)
        command=shlex.join(argv)+' >> '+shlex.quote(str(log))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(root),command],check=True)
        print(json.dumps(dict(session=name,argv=argv,log=str(log))),flush=True)
    if a.action=='smoke':
        start(f'pbs_strong_{a.arm}_smoke',[sys.executable,'-u','scripts/launch_pbs_depth_learning.py','--out',str(smoke),*common,'--smoke'],smoke/'supervisor.log');return
    if a.action=='verify':
        assert json.loads((smoke/'status.json').read_text())['kind']=='smoke_complete'
        subprocess.run([sys.executable,'-u','scripts/launch_pbs_depth_learning.py','--out',str(smoke),*common,'--smoke','--verify-resume'],check=True);return
    assert json.loads((smoke/'status.json').read_text())['kind']=='resume_verified'
    assert json.loads(Path('artifacts/pbs_strong_timing_20261112/complete.json').read_text())['complete']
    port=18805 if a.arm=='A' else 18810
    # Keep a live session while replacing the last old monitor; otherwise tmux
    # can exit between has-session and new-session during server shutdown.
    start(f'pbs_strong_{a.arm}',[sys.executable,'-u','scripts/launch_pbs_depth_learning.py','--out',str(out),*common],out/'supervisor.log')
    # Replace only the known old monitor on this port. All old learners stay paused.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:argv=(proc/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if len(argv)>1 and Path(argv[0]).name.startswith('python') and Path(argv[1]).name=='monitor_pbs_depth_learning.py' and '--port' in argv:
            if argv[argv.index('--port')+1]==str(port):os.kill(int(proc.name),signal.SIGTERM)
    time.sleep(1)
    start(f'pbs_strong_{a.arm}_dashboard',[sys.executable,'-u','scripts/monitor_pbs_depth_learning.py','--out',str(out),'--port',str(port)],out/'dashboard.log')
    (out/'launch.json').write_text(json.dumps(dict(arm=a.arm,reference=reference,indefinite=True,
        launched_at=time.time(),smoke=str(smoke),port=port),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True)
    p.add_argument('--action',choices=['smoke','verify','launch'],required=True);main(p.parse_args())
