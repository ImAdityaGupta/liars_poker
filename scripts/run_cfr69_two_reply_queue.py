"""Run M10, B, S attack diagnostics sequentially, then resume rho."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_cfr69_nested_table_first import write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--action-batch',type=int,default=4);a=ap.parse_args();root=a.root
    root.mkdir(parents=True,exist_ok=True);lock=(root/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (root/'checks.json').exists():raise ValueError('Checks required')
    config=dict(targets=['M10','B','S'],samples=64,workers=8,action_batch=a.action_batch,games=65536,batch=4096,
                optimized_decisions=[1,2],training_seed=20268300,evaluation_seed=20268400,exact_shortcuts=True)
    write_json(root/'config.json',config);state={}
    def run(target,stage,script,args):
        state.update(status='running',target=target,stage=stage,pid=os.getpid(),started=time.time(),error=None)
        write_json(root/'status.json',state)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
        with (root/f'{target}_{stage}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],check=True,stdout=f,stderr=subprocess.STDOUT)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(dict(target=target,stage=stage,status='complete',seconds=time.time()-state['started']))+'\n')
    try:
        for target in config['targets']:
            folder=root/target
            complete=json.loads((folder/'build_complete.json').read_text()) if (folder/'build_complete.json').exists() else {}
            if complete.get('completed')!=52394:
                run(target,'build','cfr69_two_reply_attack.py',['--root',root,'--target',target,'--samples',64,'--workers',8,'--action-batch',a.action_batch,'--exact-shortcuts'])
            if not (folder/'optimization.json').exists():
                run(target,'backward','cfr69_two_reply_attack.py',['--root',root,'--target',target,'--backward'])
            if not (folder/'evaluation/paired.json').exists():
                run(target,'replay','evaluate_cfr69_two_reply_attack.py',['--root',root,'--target',target,'--games',65536,'--batch',4096])
        state.update(status='complete',finished=time.time());write_json(root/'status.json',state)
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished=time.time());write_json(root/'status.json',state);raise
    finally:
        # This is a temporary user-authorized pause, not a VM stop. Resume the
        # original column from its validated completion blocks after GPU work ends.
        rho=Path('artifacts/cfr69_rho_meta_20261026/status.json')
        if rho.exists() and json.loads(rho.read_text()).get('status')=='paused':
            result=subprocess.run(['bash','scripts/start_cfr69_rho.sh'])
            write_json(root/'rho_resume.json',dict(time=time.time(),launcher_returncode=result.returncode,
                note='Launcher result; inspect rho status to verify actual progress'))

if __name__=='__main__':main()
