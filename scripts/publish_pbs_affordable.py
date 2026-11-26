"""Publish completed finite-study evidence and safely refresh only its dashboard."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_surrogate_20261120'


def processes(names):
    found=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().decode().split('\0')
            if any(Path(arg).name in names for arg in args):found.append(int(p.parent.name))
        except (OSError,UnicodeError):pass
    return found


def main(a):
    if a.queue_query_confirm_after:
        wait=a.queue_query_confirm_after
        if not Path(f'/proc/{wait}').exists():raise RuntimeError('Predecessor already finished; inspect before replacing queued study')
        for pid in processes({'run_pbs_query_batch_screen.py'}):
            args=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
            if '--confirm' not in args or '--wait-pid' not in args or int(args[args.index('--wait-pid')+1])!=wait:
                raise RuntimeError(f'An unrelated or active query screen exists: {pid}')
            os.kill(pid,signal.SIGTERM)
        with (OUT/'query_batch_confirm.log').open('ab') as log:
            p=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_query_batch_screen.py','--confirm','--wait-pid',str(wait)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(queued_query_confirmation=p.pid,wait_pid=wait)),flush=True)
    if a.complete:
        active=processes({'run_pbs_surrogate_confirmation.py','run_pbs_query_batch_screen.py','run_pbs_handoff_failure_audit.py'})
        if active:raise RuntimeError(f'Finite study still active: {active}')
        subprocess.run([sys.executable,'scripts/report_pbs_affordable.py'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable,'scripts/report_pbs_affordable_followup.py'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        status=dict(kind='affordable_attacker_study_complete',running=False,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            detail='Finite study complete. Original expensive own-D1 worker remains paused with preserved opening banks. No training resume queued.')
        for path in (OUT/'status.json',ROOT/'artifacts/pbs_own_d1_20261119/optimization_status.json'):
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(path)
        print(json.dumps(status),flush=True)
    if a.dashboard:
        for pid in processes({'monitor_pbs_affordable.py'}):os.kill(pid,signal.SIGTERM)
        time.sleep(.5)
        with (OUT/'dashboard.log').open('ab') as log:
            p=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_affordable.py','--port','18810'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/'dashboard_pid.json').write_text(json.dumps(dict(pid=p.pid))+'\n');print(json.dumps(dict(dashboard_pid=p.pid)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');p.add_argument('--dashboard',action='store_true');p.add_argument('--queue-query-confirm-after',type=int);main(p.parse_args())
