"""Validate full-size streamed scoring, then launch the authorized finite run."""
import json,os,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_gsg_20261118'
os.chdir(ROOT)

def detached(script,log,*args):
    with (OUT/log).open('a') as f:
        child=subprocess.Popen([sys.executable,'-u',f'scripts/{script}',*args],
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return child.pid

def main():
    # No competing GPU worker is allowed. Dashboard replacement is narrowly
    # limited to the obsolete publisher observed before this launch.
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if active:raise RuntimeError(f'GPU still has compute processes: {active}')
    with (OUT/'memory_smoke.log').open('a') as f:
        subprocess.run([sys.executable,'-u','scripts/run_pbs_gsg.py','--memory-smoke'],
            stdout=f,stderr=subprocess.STDOUT,check=True)
    gate=json.loads((OUT/'memory_smoke/status.json').read_text())
    assert gate['kind']=='complete',gate
    old=47057;path=Path(f'/proc/{old}/cmdline')
    if path.exists():
        cmd=path.read_bytes()
        if b'monitor_pbs_dense_data.py' not in cmd:raise RuntimeError('Dashboard PID changed; inspect it')
        os.kill(old,signal.SIGTERM);time.sleep(1)
    dashboard=detached('monitor_pbs_gsg.py','dashboard.log','--port','18810')
    subprocess.run([sys.executable,'scripts/run_pbs_gsg.py','--launch','--games','64'],check=True)
    report=detached('report_pbs_gsg.py','report.log','--watch')
    receipt=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),dashboard_pid=dashboard,
        reporter_pid=report,worker=json.loads((OUT/'worker_pid.json').read_text()),memory_gate=gate)
    (OUT/'launch_receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
