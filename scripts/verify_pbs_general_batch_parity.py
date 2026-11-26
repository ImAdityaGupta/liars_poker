"""Canonical-budget batch sensitivity; preserve and resume the live worker."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_general_block_response import observe_uniform,clear
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_own_d1_20261119')

@torch.no_grad()
def check():
    d,t,c=setup();prepare_legacy();result=[]
    for tag,requested in (('A011',35),('A011',50),('HALF0',50)):
        agent=make_agent(tag,d,t,c,{})
        last,x,y=rows(requested,8,d.device);draws=torch.full((8,),247)
        packet=observe_uniform(agent,last,0,x,y,draws)
        tr=agent.tree(last,0);ee=list(range(int(tr.degrees[0])))
        average=packet.mean[:,ee]/packet.mean[:,ee].sum(1,keepdim=True).clamp_min(1e-30)
        mean_errors=[];root_tv=[];sample_errors=[];belief_errors=[]
        for i in range(8):
            single=observe_uniform(agent,last,0,x[i:i+1],y[i:i+1],draws[i:i+1])
            pi=single.mean[:,ee]/single.mean[:,ee].sum(1,keepdim=True).clamp_min(1e-30)
            mean_errors.append(float((packet.mean[i]-single.mean[0]).abs().max()))
            root_tv.append(float((average[i]-pi[0]).abs().sum(0).mean()/2))
            sample_errors.append(float((packet.sampled[i]-single.sampled[0]).abs().max()))
            belief_errors.append(float((packet.belief[i]-single.belief[0]).abs().max()))
        row=dict(target=tag,last=last,updates=agent.budget(last,0),batch=8,
            max_moment_error=max(mean_errors),mean_root_action_tv=sum(root_tv)/8,
            max_root_action_tv=max(root_tv),max_sample_error=max(sample_errors),max_belief_error=max(belief_errors))
        result.append(row);atomic_json(OUT/'full_budget_batch_parity.json',result);print(json.dumps(row),flush=True)
        del packet,agent;gc.collect();torch.cuda.empty_cache()

def main(a):
    if a.child:check();return
    pid=json.loads((OUT/'worker_pid.json').read_text())['pid']
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes();assert b'run_pbs_general_d1.py' in cmd
    began=time.time();os.kill(pid,signal.SIGSTOP)
    atomic_json(OUT/'batch_parity_pause.json',dict(worker_pid=pid,paused=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        with (OUT/'full_budget_batch_parity.log').open('w') as f:
            result=subprocess.run([sys.executable,__file__,'--child'],stdout=f,stderr=subprocess.STDOUT,timeout=360)
        if result.returncode:raise RuntimeError('Batch parity check failed; inspect its log')
    finally:
        os.kill(pid,signal.SIGCONT)
        atomic_json(OUT/'batch_parity_pause.json',dict(worker_pid=pid,paused=False,seconds=time.time()-began,
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(dict(resumed=pid,seconds=time.time()-began)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');main(p.parse_args())
