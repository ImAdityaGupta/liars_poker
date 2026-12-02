"""Test a GIL-safe pending callback on an expendable CPU-only Python process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic

def main(a):
    folder=OUT/'pending_callback_check';folder.mkdir(exist_ok=True)
    if a.target:
        counter=0
        while True:
            counter+=1;atomic(folder/'heartbeat.json',dict(counter=counter));time.sleep(.05)
    target=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_pending_callback','--target'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        time.sleep(.5)
        command=f"from pathlib import Path; Path({str(folder/'callback.txt')!r}).write_text('pending callback ran with Python state intact')"
        gdb=folder/'commands.gdb'
        gdb.write_text('set pagination off\nset confirm off\n'+
            'call (int)Py_AddPendingCall((int(*)(void*))PyRun_SimpleString, (void*)(char*)strdup('+json.dumps(command)+'))\n'+
            'detach\nquit\n')
        p=subprocess.run(['gdb','-q','-batch','-p',str(target.pid),'-x',str(gdb)],capture_output=True,text=True,timeout=15)
        (folder/'gdb.log').write_text(p.stdout+p.stderr)
        time.sleep(.3)
        before=json.loads((folder/'heartbeat.json').read_text())['counter'];time.sleep(.3)
        after=json.loads((folder/'heartbeat.json').read_text())['counter']
        result=dict(passed=p.returncode==0 and (folder/'callback.txt').exists() and after>before,
            gdb_exit=p.returncode,heartbeat_before=before,heartbeat_after=after)
        atomic(folder/'result.json',result);print(json.dumps(result))
        if not result['passed']:print((p.stdout+p.stderr)[-4000:])
    finally:target.terminate();target.wait(timeout=10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--target',action='store_true');main(p.parse_args())
