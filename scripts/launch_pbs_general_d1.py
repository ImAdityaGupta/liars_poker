"""Detached launcher with PID checks, source receipt and existing-port reuse."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
from scripts.pbs_matrix_extension import sha

OUT=Path('artifacts/pbs_own_d1_20261119')

def command(pid):
    try:return Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except OSError:return ''

def dashboard():
    for p in Path('/proc').iterdir():
        cmd=command(p.name) if p.name.isdigit() else ''
        if cmd and Path(cmd.split(' ',1)[0]).name.startswith('python') and ('scripts/monitor_pbs_gsg.py' in cmd or 'scripts/monitor_pbs_general_d1.py' in cmd):
            os.kill(int(p.name),signal.SIGTERM)
    time.sleep(.5)
    with (OUT/'dashboard.log').open('a') as f:
        monitor=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_general_d1.py','--port','18810'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return monitor.pid

def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.dashboard_only:
        receipt=json.loads((OUT/'launch_receipt.json').read_text())
        assert 'scripts/run_pbs_general_d1.py' in command(receipt['worker_pid']), 'Worker is not active'
        receipt.update(dashboard_pid=dashboard(),dashboard_refreshed=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(OUT/'launch_receipt.json',receipt);print(json.dumps(receipt));return
    gate=json.loads((OUT/'gpu_validation.json').read_text());assert gate['passed']
    assert gate['code']=={p:sha('scripts/'+p) for p in gate['code']},'Validation source changed'
    selection=json.loads((OUT/'batch_selection.json').read_text());assert selection['passed']
    timings=json.loads((OUT/'benchmarks.json').read_text())
    assert all(r['batch']==1 for r in timings if r['target']=='A011'), 'A011 batching failed its full-budget parity gate'
    smoke=json.loads((OUT/'memory2'/'status.json').read_text())
    assert smoke['kind']=='complete' and not smoke.get('failures'),'Full-size smoke failed'
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            cmd=command(p.name)
            if not cmd or not Path(cmd.split(' ',1)[0]).name.startswith('python'):continue
            if 'scripts/run_pbs_general_d1.py' in cmd:raise RuntimeError('Own-D1 worker already running: '+p.name)
            if 'scripts/benchmark_pbs_general_d1.py' in cmd or 'scripts/validate_pbs_general_d1_gpu.py' in cmd:
                raise RuntimeError('GPU validation/benchmark still running: '+p.name)
    sources=['pbs_general_block_response.py','pbs_general_d1_eval.py','run_pbs_general_d1.py','monitor_pbs_general_d1.py']
    atomic_json(OUT/'source_receipt.json',{p:sha('scripts/'+p) for p in sources})
    with (OUT/'worker.log').open('a') as f:
        worker=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_general_d1.py','--games',str(a.games)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(OUT/'worker_pid.json',dict(pid=worker.pid))
    receipt=dict(worker_pid=worker.pid,dashboard_pid=dashboard(),games_per_seat=a.games,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(OUT/'launch_receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=64);p.add_argument('--dashboard-only',action='store_true');main(p.parse_args())
