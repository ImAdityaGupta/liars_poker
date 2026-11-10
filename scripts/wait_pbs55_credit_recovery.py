"""Bounded laptop recovery of existing GPUs; never rents or destroys instances."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/credit_recovery_20261103'
VAST=ROOT/'.venv/Scripts/vastai.exe'
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)

def run(args,**kwargs):
    (ROOT/'REMOTE_EXPERIMENTS.md').read_text(encoding='utf-8')
    return subprocess.run([str(a) for a in args],cwd=ROOT,capture_output=True,text=True,
        encoding='utf-8',timeout=kwargs.pop('timeout',60),creationflags=FLAGS,**kwargs)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # One local recovery worker, even if a launch is accidentally repeated.
    import msvcrt
    lock=(OUT/'worker.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    remaining={55757575:'55',58333403:'pbs'}
    deadline=time.time()+2*3600
    while remaining and time.time()<deadline:
        if (OUT/'STOP').exists():break
        try:
            response=run([VAST,'show','instances','--raw']);response.check_returncode()
            instances={v['id']:v for v in json.loads(response.stdout)}
            states={}
            for ident,role in list(remaining.items()):
                vm=instances.get(ident,{})
                if vm.get('actual_status')!='running':
                    start=run([VAST,'start','instance',ident])
                    states[str(ident)]=dict(stage='waiting_for_host',actual=vm.get('actual_status'),message=start.stdout.strip()[-400:])
                    continue
                endpoint=run([VAST,'ssh-url',ident]);endpoint.check_returncode()
                direct=urlparse(endpoint.stdout.strip())
                candidates=[(direct.hostname,direct.port),(vm['ssh_host'],vm['ssh_port'])]
                states[str(ident)]=dict(stage='waiting_for_ssh')
                for host,port in candidates:
                    ssh=['ssh','-i',Path.home()/'.ssh/arena_key','-o','BatchMode=yes','-o','ConnectTimeout=15','-p',port,'root@'+host]
                    try:
                        probe=run(ssh+['test -d /root/liars_poker'],timeout=25)
                    except subprocess.TimeoutExpired:
                        continue
                    if probe.returncode:continue
                    script=(ROOT/'scripts/recover_pbs55_credit_20261103.py').read_text()
                    res=run(ssh+['cd /root/liars_poker && /venv/main/bin/python - '+role],input=script,timeout=150)
                    (OUT/f'{role}_recovery.stderr').write_text(res.stderr,encoding='utf-8')
                    res.check_returncode()
                    report=json.loads(res.stdout)
                    (OUT/f'{role}_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                    states[str(ident)]=dict(stage=report['action'],host=host,port=port)
                    # Explicit failures require inspection; don't repeat mutations.
                    del remaining[ident]
                    break
            status=dict(time=time.time(),pid=os.getpid(),deadline=deadline,remaining=list(remaining),states=states)
        except Exception as exc:
            status=dict(time=time.time(),pid=os.getpid(),deadline=deadline,remaining=list(remaining),error=str(exc))
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        print(json.dumps(status),flush=True)
        if remaining:time.sleep(120)
    print(json.dumps(dict(finished=True,time=time.time(),remaining=list(remaining))),flush=True)

if __name__=='__main__':main()
