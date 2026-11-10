"""Resume the existing fresh PBS run when its rented GPU becomes available."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/pbs55_fresh_credit_recovery_20261108'
VAST = ROOT / '.venv/Scripts/vastai.exe'
INSTANCE = 58333403
REMOTE = r'''
import json, os, shutil, subprocess
from pathlib import Path
root=Path('/root/liars_poker');os.chdir(root)
out=root/'artifacts/pbs55_fresh_data_20261108'
summary=json.loads((out/'summary.json').read_text())
active=summary['active']
processes=subprocess.check_output(['ps','-eo','args'],text=True)
running='scripts/run_pbs55_fresh_data.py' in processes
session=lambda name: subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
if not session('pbs55_monitor'):
    subprocess.run(['tmux','new-session','-d','-s','pbs55_monitor','-c',str(root),
        '/venv/main/bin/python scripts/monitor_pbs55_fresh_data.py --out artifacts/pbs55_fresh_data_20261108 --port 18810'],check=True)
action='already_running' if running else 'completed' if active.get('completed') else 'needs_resume'
if action=='needs_resume':
    assert (out/'checkpoint.pt').is_file(), 'Missing checkpoint; do not start from scratch'
    assert not (out/'PAUSE').exists(), 'Explicit pause marker requires review'
    assert shutil.disk_usage(root).free>12*2**30, 'Disk guard'
    assert not session('pbs55_fresh_data'), 'Existing session requires inspection'
    assert not any('scripts/run_pbs' in line for line in processes.splitlines()), 'Another research job is active'
    subprocess.run(['tmux','new-session','-d','-s','pbs55_fresh_data','-c',str(root),
        'bash scripts/start_pbs55_fresh_data.sh'],check=True)
    action='launched'
print(json.dumps(dict(action=action,active=active,evaluations=summary['evaluations'],
    status=json.loads((out/'status.json').read_text()),free_gib=shutil.disk_usage(root).free/2**30,
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True))))
'''


def run(args, timeout=60, **kwargs):
    (ROOT / 'REMOTE_EXPERIMENTS.md').read_text(encoding='utf-8')
    return subprocess.run([str(x) for x in args], cwd=ROOT, capture_output=True,
                          text=True, encoding='utf-8', timeout=timeout,
                          creationflags=subprocess.CREATE_NO_WINDOW, **kwargs)


def main():
    import msvcrt
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'worker.lock').open('a+b')
    lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    deadline = time.time() + 12 * 3600
    while time.time() < deadline and not (OUT / 'STOP').exists():
        delay = 300
        status = dict(time=time.time(), pid=os.getpid(), deadline=deadline, instance=INSTANCE)
        try:
            response = run([VAST, 'show', 'instances', '--raw']); response.check_returncode()
            vm = next(v for v in json.loads(response.stdout) if v['id'] == INSTANCE)
            status.update(actual=vm.get('actual_status'), intended=vm.get('intended_status'))
            if vm['actual_status'] != 'running':
                result = run([VAST, 'start', 'instance', INSTANCE])
                status.update(stage='waiting_for_host', message=result.stdout.strip()[-400:])
            else:
                endpoint = run([VAST, 'ssh-url', INSTANCE]); endpoint.check_returncode()
                direct = urlparse(endpoint.stdout.strip())
                status['stage'] = 'waiting_for_ssh'
                for host, port in [(direct.hostname, direct.port), (vm['ssh_host'], vm['ssh_port'])]:
                    ssh = ['ssh', '-i', Path.home()/'.ssh/arena_key', '-o', 'BatchMode=yes',
                           '-o', 'ConnectTimeout=12', '-p', port, 'root@'+host]
                    try:
                        probe = run(ssh+['test -d /root/liars_poker'], timeout=20)
                    except subprocess.TimeoutExpired:
                        continue
                    if probe.returncode:
                        continue
                    result = run(ssh+['/venv/main/bin/python -'], input=REMOTE, timeout=60)
                    if result.returncode:
                        status.update(stage='recovery_needs_review', error=result.stderr[-3000:])
                    else:
                        report = json.loads(result.stdout)
                        (OUT/'recovered_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                        status.update(stage=report['action'], host=host, port=port, round=report['active']['round'])
                        delay = 30
                    break
        except Exception as exc:
            status.update(stage='retry_error', error=str(exc))
        temp = OUT/'status.tmp'
        temp.write_text(json.dumps(status, indent=2), encoding='utf-8'); temp.replace(OUT/'status.json')
        print(json.dumps(status), flush=True)
        if status['stage'] in ('already_running', 'completed', 'recovery_needs_review'):
            return
        time.sleep(delay)
    print(json.dumps(dict(stage='retry_window_finished', time=time.time())), flush=True)


if __name__ == '__main__':
    main()
