"""Remote launch gate: pause the old learner, require an idle GPU, start finite work."""
import json, os, subprocess, sys, time
from pathlib import Path


def main():
    root=Path('/root/liars_poker');os.chdir(root)
    out=root/'artifacts/pbs_half_followup_20261115';out.mkdir(parents=True,exist_ok=True)
    # Existing supervisors honor these markers. Do not kill a compute worker.
    for directory in ('pbs_half_learning_20261115','pbs_strong_B_20261112'):
        target=root/'artifacts'/directory
        assert target.is_dir(), target
        (target/'PAUSE').touch()
    existing=[]; monitors=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes().replace(b'\0',b' ').decode()
        except (OSError,UnicodeError):continue
        if 'run_pbs_half_followup.py' in cmd:
            existing.append(int(path.parent.name))
        if any(name in cmd for name in ('run_pbs_baseline_learning.py','queue_pbs_baseline_learning.py')):
            raise RuntimeError('Previous learner/supervisor still active; PAUSE set, retry after it exits')
        if 'monitor_pbs_baseline_learning.py' in cmd:monitors.append(int(path.parent.name))
    if existing:
        print(json.dumps(dict(kind='already_running',pids=existing)));return
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text()).get('kind')=='complete':
        print(json.dumps(dict(kind='already_complete')));return
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                       capture_output=True,text=True,check=True)
    assert not gpu.stdout.strip(), 'GPU has active compute processes; refusing concurrent launch'
    subprocess.run([sys.executable,'scripts/run_pbs_half_followup.py','--help'],capture_output=True,check=True)
    with (out/'runner.log').open('a') as f:
        child=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_half_followup.py'],stdout=f,
                               stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (out/'launch.json').write_text(json.dumps(receipt))
    time.sleep(3)
    if child.poll() is not None:raise RuntimeError(f'Worker exited early with code {child.returncode}; inspect runner.log')
    if not monitors:
        with (out/'dashboard.log').open('a') as f:
            dashboard=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_baseline_learning.py'],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        receipt['dashboard_pid']=dashboard.pid
    print(json.dumps(dict(kind='launched',**receipt)))


if __name__=='__main__':main()
