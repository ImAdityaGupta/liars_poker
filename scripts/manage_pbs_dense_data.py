"""Small, explicit lifecycle helper for the November 16 dense-data experiment."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
OUT=Path('artifacts/pbs_dense_data_20261116')
OLD=Path('artifacts/pbs_current_half_20261116')

def stop_matching(name):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:cmd=(entry/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError):continue
        if any(arg.endswith(('/'+name).encode()) for arg in cmd):
            os.kill(int(entry.name),signal.SIGTERM)
            print(json.dumps(dict(stopped=int(entry.name),script=name)),flush=True)

def launch(name,args):
    with (OUT/f'{name}.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u',*args],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(OUT/f'{name}_launch.json',dict(pid=p.pid,args=args,time=time.time()))
    print(json.dumps(dict(launched=name,pid=p.pid)),flush=True)

def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.stage=='probe':
        assert (OLD/'checkpoint.pt').exists()
        (OLD/'PAUSE').write_text('Superseded by large ordinary-data branch; last completed checkpoint retained.\n')
        stop_matching('queue_pbs_current_half_night.py')
        stop_matching('run_pbs_current_half_learning.py')
        time.sleep(3)
        launch('probe',['scripts/probe_pbs_dense_data.py','--source',str(OLD/'checkpoint.pt'),'--out',str(OUT)])
    elif a.stage=='smoke':
        launch('smoke',['scripts/run_pbs_dense_data.py','--out',str(OUT/'smoke'),'--source',str(OLD/'checkpoint.pt'),'--smoke'])
    elif a.stage=='start':
        assert json.loads((OUT/'gates.json').read_text())['passed']
        assert (OUT/'probe.json').exists()
        launch('supervisor',['scripts/queue_pbs_dense_data.py','--out',str(OUT),'--source',str(OLD/'checkpoint.pt')])
    elif a.stage=='dashboard':
        stop_matching('monitor_pbs_current_half.py');stop_matching('monitor_pbs_dense_data.py')
        launch('dashboard',['scripts/monitor_pbs_dense_data.py','--out',str(OUT)])
    else:
        for file in ('probe_progress.json','probe.json','smoke/status.json','supervisor.json','status.json'):
            path=OUT/file
            if path.exists():print(file,path.read_text()[-6000:])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['probe','smoke','start','dashboard','status']);main(p.parse_args())
