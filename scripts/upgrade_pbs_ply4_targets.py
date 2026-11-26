"""Upgrade just the expensive low-claim ply-4 teachers on identical PBSs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_selective_search import SelectiveSearch
from scripts.pbs_protected_supervision import QueryTeacher
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json,save


def main(a):
    root=Path(a.source);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    pack=torch.load(root/'targets.pt',map_location='cpu',weights_only=False);old=pack['queries']
    q={k:v.clone() for k,v in old.items()}
    state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    d,t,c=game55('cuda');net=make_model(d,t,c,state['model_config'],state['model']).eval();del state
    search=SelectiveSearch(d,t,net,refresh=4,deep_updates=4096,proposal_path='artifacts/reference_hybrid152k/average_policy',stable_numerics=False)
    teacher=QueryTeacher(search,updates=4096)
    started=time.perf_counter();done=0;changes=[]
    for last in sorted(set(q['last'][q['zone']==0].tolist())):
        ids=((q['zone']==0)&(q['last']==last)).nonzero().flatten()
        for ix in ids.split(teacher.batch(last)):
            rec,seconds=teacher.solve(q,ix)
            w=hand_weights(d,q['x'][ix].cuda(),q['y'][ix].cuda())
            mse=sum(((rec[f'v{s}'].cuda()-old[f'v{s}'][ix].cuda()).square()*w[s]).sum(1) for s in (0,1))/2
            for k in ('v0','v1','teacher_updates'):q[k][ix]=rec[k]
            done+=len(ix);changes.extend(mse.tolist())
            save(out/'targets.pt',dict(**{k:v for k,v in pack.items() if k!='queries'},queries=q,upgraded_early=done))
            event=dict(kind='upgrade',last=last,rows=len(ix),completed=done,total=int((q['zone']==0).sum()),batch_seconds=seconds,
                       target_rmse=float(mse.mean().sqrt()),elapsed=time.perf_counter()-started)
            atomic_json(out/'status.json',event)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
    teacher.clear();gc.collect();torch.cuda.empty_cache()
    result=dict(kind='complete',rows=done,target_rmse=float(torch.tensor(changes).mean().sqrt()),seconds=time.perf_counter()-started)
    atomic_json(out/'data_results.json',result);atomic_json(out/'status.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'pid.json',dict(pid=proc.pid));print(json.dumps(dict(pid=proc.pid)))
    else:
        try:main(a)
        except Exception:
            atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
