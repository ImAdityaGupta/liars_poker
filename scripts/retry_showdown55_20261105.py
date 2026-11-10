"""Restore the existing 5v5 trainer when its provider GPU becomes available.

No rentals, deletions, recipe changes or research-GPU actions. Bounded36h retry.
"""
import json,os,subprocess,time
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs55_20261105_recovery';OUT.mkdir(parents=True,exist_ok=True)
def run(args,**kw):
    (ROOT/'REMOTE_EXPERIMENTS.md').read_text(encoding='utf-8')
    return subprocess.run([str(v) for v in args],cwd=ROOT,capture_output=True,text=True,
        timeout=kw.pop('timeout',60),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),**kw)
def main():
    import msvcrt
    lock=(OUT/'worker.lock').open('a+b');lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    deadline_path=OUT/'deadline.json'
    if deadline_path.exists():
        until=json.loads(deadline_path.read_text(encoding='utf-8-sig'))['deadline_unix']
    else:
        until=time.time()+36*3600
        deadline_path.write_text(json.dumps(dict(deadline_unix=until)),encoding='utf-8')
    while time.time()<until and not (OUT/'STOP').exists():
        until=json.loads(deadline_path.read_text(encoding='utf-8-sig'))['deadline_unix']
        try:
            r=run([ROOT/'.venv/Scripts/vastai.exe','show','instances','--raw']);r.check_returncode()
            v=next(v for v in json.loads(r.stdout) if v['id']==55757575)
            state=dict(pid=os.getpid(),time=time.time(),deadline_unix=until,stage='waiting_for_host',actual=v.get('actual_status'))
            if v.get('actual_status')!='running':
                r=run([ROOT/'.venv/Scripts/vastai.exe','start','instance','55757575']);state['message']=r.stdout[-300:]
            else:
                r=run([ROOT/'.venv/Scripts/vastai.exe','ssh-url','55757575']);r.check_returncode();e=urlparse(r.stdout.strip())
                for host,port in ((e.hostname,e.port),(v['ssh_host'],v['ssh_port'])):
                    ssh=['ssh','-i',Path.home()/'.ssh/arena_key','-o','BatchMode=yes','-o','ConnectTimeout=15','-p',port,'root@'+host]
                    probe=run(ssh+['test -d /root/liars_poker'])
                    if probe.returncode:continue
                    script=(ROOT/'scripts/recover_pbs55_credit_20261103.py').read_text()
                    r=run(ssh+['cd /root/liars_poker && /venv/main/bin/python - 55'],input=script,timeout=150)
                    r.check_returncode();result=json.loads(r.stdout)
                    state.update(stage=result['action'],host=host,port=port)
                    (OUT/'result.json').write_text(json.dumps(result,indent=2))
                    (OUT/'status.json').write_text(json.dumps(state,indent=2))
                    return
            (OUT/'status.json').write_text(json.dumps(state,indent=2))
        except Exception as e:
            (OUT/'status.json').write_text(json.dumps(dict(time=time.time(),stage='retry',error=str(e))))
        time.sleep(300)
    (OUT/'status.json').write_text(json.dumps(dict(time=time.time(),stage='retry_window_finished')))
if __name__=='__main__':main()
