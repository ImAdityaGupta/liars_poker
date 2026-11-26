"""Detach only the approved isolated study, leaving old paused work untouched."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_repair_20261120'


def detached(script,args,log):
    with (OUT/log).open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','scripts/'+script,*args],cwd=ROOT,
                           stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid


def main(a):
    os.chdir(ROOT);OUT.mkdir(exist_ok=True,parents=True)
    if not a.dashboard_only:
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                cmd=p.read_bytes()
                if b'/python' in cmd and any(n in cmd for n in (b'run_pbs_repair_diagnostic.py',b'run_pbs_repair_suffix.py',b'run_pbs_repair_campaign.py')):
                    raise RuntimeError('Study worker already exists: '+p.parts[-2])
            except FileNotFoundError:pass
        pid=detached('run_pbs_repair_diagnostic.py',['--indices',a.indices,'--arms',a.arms],'diagnostic.log')
        (OUT/'worker_pid.json').write_text(json.dumps(dict(pid=pid)))
    # Replace only the dashboard on this study's established port.
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            cmd=p.read_bytes()
            if b'/python' in cmd and (b'monitor_pbs_affordable.py' in cmd or b'monitor_pbs_repair.py' in cmd):
                os.kill(int(p.parts[-2]),signal.SIGTERM)
        except FileNotFoundError:pass
    time.sleep(1)
    dash=detached('monitor_pbs_repair.py',['--port','18810'],'dashboard.log')
    (OUT/'dashboard_pid.json').write_text(json.dumps(dict(pid=dash)))
    print(json.dumps(dict(dashboard=dash,worker=None if a.dashboard_only else pid)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dashboard-only',action='store_true')
    p.add_argument('--indices',default='pilot');p.add_argument('--arms',default='half512,half2048,half_avg512,neural512,neural2048,neural_avg512,neural_avg2048,protect512,full512')
    main(p.parse_args())
