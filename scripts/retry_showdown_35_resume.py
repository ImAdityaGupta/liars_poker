"""Retry the authorized existing 5v3/3v5 VM for two hours; never rent a VM."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
VAST = ROOT/'.venv/Scripts/vastai.exe'
STATUS = ROOT/'artifacts/overnight_credit_review_20261101/restart_35.json'
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

def run(args, timeout=60):
    return subprocess.run([str(x) for x in args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout, creationflags=FLAGS)

def record(stage, **kwargs):
    data = dict(stage=stage, updated_unix=time.time(), pid=os.getpid(), **kwargs)
    STATUS.write_text(json.dumps(data, indent=2)); print(json.dumps(data), flush=True)

def main():
    deadline = time.time()+2*3600
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        try:
            result = run([VAST, 'show', 'instances', '--raw'])
            result.check_returncode()
            vm = next(x for x in json.loads(result.stdout) if x['id']==55757575)
            if vm.get('actual_status') != 'running':
                result = run([VAST, 'start', 'instance', '55757575'])
                record('waiting_for_host', attempt=attempt, message=result.stdout.strip()[-400:])
            else:
                result = run([VAST, 'ssh-url', '55757575']); result.check_returncode()
                endpoint = urlparse(result.stdout.strip())
                assert endpoint.hostname and endpoint.port
                key = Path.home()/'.ssh/arena_key'
                ssh = ['ssh', '-i', key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                       '-p', str(endpoint.port), 'root@'+endpoint.hostname]
                check = run(ssh+['tmux has-session -t =showdown_hybrid34'])
                if check.returncode == 0:
                    record('existing_queue_present', host=endpoint.hostname, port=endpoint.port)
                    return
                result = run(['scp', '-i', key, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                              '-P', str(endpoint.port), ROOT/'scripts/resume_showdown_after_credit_stop.py',
                              'root@'+endpoint.hostname+':/root/liars_poker/scripts/'])
                result.check_returncode()
                result = run(ssh+['cd /root/liars_poker && /venv/main/bin/python scripts/resume_showdown_after_credit_stop.py 35'], timeout=120)
                result.check_returncode()
                record('queue_launched', host=endpoint.hostname, port=endpoint.port)
                return
        except Exception as error:
            record('retry_error', attempt=attempt, error=str(error)[:600])
        time.sleep(300)
    record('host_unavailable_timeout')

if __name__ == '__main__':
    main()
