"""Finite real-PBS checks for broad teacher dispatch and scoring precision."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_selective_search import SelectiveSearch
from scripts.pbs_protected_supervision import QueryTeacher
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_terminal_solver import TerminalEngine
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    root=Path(a.source);captured=torch.load(root/'captured.pt',map_location='cpu',weights_only=False)['queries']
    pack=torch.load(root/'targets.pt',map_location='cpu',weights_only=False);q=pack['queries']
    d,t,c=game55('cuda');state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    net=make_model(d,t,c,state['model_config'],state['model']).eval();del state
    search=SelectiveSearch(d,t,net,deep_updates=512,proposal_path='artifacts/reference_hybrid152k/average_policy')
    teacher=QueryTeacher(search);eligible=captured['last'][(captured['last']>=44)&(captured['last']<=55)]
    last=min(set(eligible.tolist()),key=lambda z:abs(z-48))
    ids=(captured['last']==last).nonzero().flatten()[:8]
    assert len(ids)>0 and len(captured['actor'][ids].unique())==1
    rec,elapsed=teacher.solve(captured,ids)
    assert bool((rec['teacher_kind']==1).all());teacher.clear()
    result=dict(broad=dict(last=last,raises_remaining=68-last,rows=len(ids),seconds=elapsed,
        updates=512,max_abs_value=max(float(rec[k].abs().max()) for k in ('v0','v1'))))
    # Score one identical frozen strategy under high/highest/double arithmetic.
    ix=int(torch.argsort(q['terminal_gap_percent'].nan_to_num(100))[0]);last=int(q['last'][ix]);actor=int(q['actor'][ix])
    x,y=q['x'][ix:ix+1].cuda(),q['y'][ix:ix+1].cuda();tree=SharedMassTree(d,t,last,actor,depth=None,shared_calls=True)
    engine=TerminalEngine(tree,1);got=engine.run(x,y,512)
    scores={}
    for precision in ('high','highest'):
        torch.set_float32_matmul_precision(precision)
        v=tree.evaluate(got['policy'],x,y)
        scores[precision]=dict(gap=float(v['gap_percent'][0]),ev=float(v['ev'][0]))
    dtree=SharedMassTree(d.double(),t.double(),last,actor,depth=None,shared_calls=True)
    v=dtree.evaluate(dtree.normalize_strategy(got['policy'].double()),x.double(),y.double())
    scores['float64']=dict(gap=float(v['gap_percent'][0]),ev=float(v['ev'][0]))
    result['frozen_policy_scoring']=dict(index=ix,last=last,original_reported_gap=float(q['terminal_gap_percent'][ix]),scores=scores)
    # Match the original 87-row GEMM shape; single-row scoring can choose a
    # different kernel and fail to exercise reduced-precision multiplication.
    large={}
    for precision in ('high','highest'):
        torch.set_float32_matmul_precision(precision)
        v=tree.evaluate(got['policy'].expand(87,-1,-1),x.expand(87,-1),y.expand(87,-1))
        large[precision]=dict(gap=float(v['gap_percent'][0]),ev=float(v['ev'][0]))
    result['same_policy_batch87_scoring']=large
    corrected=root.parent/'repair'/'refined'/'targets.pt'
    if corrected.exists():
        new=torch.load(corrected,map_location='cpu',weights_only=False)['queries'];ids=(q['teacher_kind']==0).nonzero().flatten()
        xx,yy=q['x'][ids].cuda(),q['y'][ids].cuda();weights=hand_weights(d,xx,yy)
        mse=sum(((q[f'v{s}'][ids].cuda()-new[f'v{s}'][ids].cuda()).square()*weights[s]).sum(1) for s in (0,1))/2
        result['label_changes']=dict(hand_weighted_rmse=float(mse.mean().sqrt()),max_pbs_rmse=float(mse.max().sqrt()))
    atomic_json(Path(a.out),result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);main(p.parse_args())
