"""Launch one dedicated arm after its validated common initialization exists."""
import os,json,sys,time,subprocess,argparse,signal
from pathlib import Path

def main(a):
    root=Path('/root/liars_poker');out=root/f'artifacts/pbs55_seat_{a.arm}_20261110';out.mkdir(parents=True,exist_ok=True)
    port=18805 if a.arm=='A' else 18810
    # Replace only the obsolete dashboard bound to this known research port.
    import psutil
    for conn in psutil.net_connections(kind='tcp'):
        if conn.status=='LISTEN' and conn.laddr.port==port and conn.pid:
            proc=psutil.Process(conn.pid);cmd=' '.join(proc.cmdline())
            if 'monitor_' not in cmd:raise RuntimeError(f'Unexpected listener on {port}')
            proc.terminate()
            try:proc.wait(10)
            except psutil.TimeoutExpired:
                # An orphaned monitor can remain a zombie until PID 1 reaps
                # it. Its sockets are closed; it must not block replacement.
                if proc.status()!=psutil.STATUS_ZOMBIE:raise
    if not (out/'config.json').exists():
        (out/'config.json').write_text(json.dumps(dict(arm=a.arm,indefinite=True)))
        (out/'status.json').write_text(json.dumps(dict(kind='waiting_for_common_initialization',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
    with (out/'dashboard.log').open('ab') as f:
        subprocess.Popen([sys.executable,'scripts/monitor_pbs_seat_dual.py','--out',str(out),'--port',str(port)],cwd=root,stdout=f,stderr=f,start_new_session=True)
    if a.dashboard_only:return
    initial=root/'artifacts/pbs55_seat_common_20261110/initial.pt'
    while not (initial.parent/'ready.json').exists():time.sleep(10)
    assert initial.exists()
    opponent=(root/'artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i/average_policy'
              if a.arm=='A' else root/'artifacts/pbs55_20261105/reference74k_import/average_policy')
    assert opponent.exists(),opponent
    cmd=[sys.executable,'scripts/run_pbs_seat_dual.py','--arm',a.arm,'--out',str(out),'--opponent',str(opponent),
         '--coefficients','artifacts/pbs55_seat_common_20261110/coefficients.json']
    if a.arm=='B':cmd+=['--tuning','artifacts/pbs55_seat_common_20261110/tuning.json']
    for attempt in range(4):
        # A worker survives its launcher's SSH connection. Adopt it by waiting
        # for the shared lock, rather than starting a competing writer.
        import fcntl
        with (out.parent/'pbs_dual_gpu.lock').open('a') as owner:
            while True:
                if (out/'PAUSE').exists():return
                try:
                    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    fcntl.flock(owner,fcntl.LOCK_UN);break
                except BlockingIOError:time.sleep(10)
        with (out/'train.log').open('ab') as f:r=subprocess.run(cmd,cwd=root,stdout=f,stderr=f)
        if r.returncode==0:return
        if attempt<3:time.sleep(60)
    raise RuntimeError('Learner failed four times; inspect status/train.log')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--dashboard-only',action='store_true');main(p.parse_args())
