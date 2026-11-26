"""Finite production-size CUDA numerical gates on frozen B12 PBSs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_target_budget_diagnostic import solve_summary
from scripts.pbs_plateau_diagnostics import write_json
from scripts.pbs_terminal_solver import TerminalEngine


@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path(a.source,'PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    package=torch.load(a.panel,map_location='cpu',weights_only=False);data=package['data']
    d,t,c=game55('cuda');records=[];start=time.perf_counter()
    def log(**r):
        records.append(r);print(json.dumps(r),flush=True)
        write_json(out/'numerical_results.json',dict(records=records,seconds=time.perf_counter()-start))
    def compare(a,b,x,y,deal):
        m0=x*(y@deal.T);m0/=m0.sum(1,keepdim=True)
        m1=y*(x@deal);m1/=m1.sum(1,keepdim=True)
        m0=m0.cpu();m1=m1.cpu()
        v=(a['values']-b['values']).abs()
        return dict(value_max=float(v.max()),value_rmse=float((sum((v[:,s].square()*m).sum(1) for s,m in enumerate((m0,m1)))/2).mean().sqrt()),
            root_policy_max=float((a['policy']-b['policy']).abs().max()))
    for dtype in (torch.float64,torch.float32):
        dd,tt=d.to(dtype),t.to(dtype)
        net=make_model(d,t,c,package['model_config'],package['model']).to(dtype).eval()
        for group in (package['groups'][3],package['groups'][5],package['groups'][-1]):
            ids=group['rows'][:4];last=int(data['last'][ids[0]])
            if last>=67:continue
            x,y=data['x'][ids].cuda().to(dtype),data['y'][ids].cuda().to(dtype)
            for actor in (0,1):
                xx,yy=(x,y) if actor==0 else (y,x)
                tree=SharedMassTree(dd,tt,last,actor,depth=2,shared_calls=True)
                broad=BroadAvgEngine(tree,net,len(ids),refresh=1,graph=False,stable_numerics=True)
                compact=RepresentationEngine(tree,net,len(ids),refresh=1,graph=False,stable_numerics=True)
                one=solve_summary(broad,xx,yy,64,True);two=solve_summary(compact,xx,yy,64,False)
                log(kind='implementation',dtype=str(dtype),last=last,actor=actor,**compare(one,two,xx,yy,dd))
                for method,cls in (('broad',BroadAvgEngine),('compact',RepresentationEngine)):
                    ref=one if method=='broad' else two
                    engine=cls(tree,net,len(ids),refresh=1,graph=True,stable_numerics=True)
                    graph=solve_summary(engine,xx,yy,64,method=='broad')
                    log(kind='graph',dtype=str(dtype),last=last,actor=actor,method=method,**compare(ref,graph,xx,yy,dd))
                    single=cls(tree,net,1,refresh=1,graph=False,stable_numerics=True)
                    row=solve_summary(single,xx[:1],yy[:1],64,method=='broad')
                    first={k:v[:1] for k,v in ref.items() if torch.is_tensor(v)}
                    log(kind='batch',dtype=str(dtype),last=last,actor=actor,method=method,**compare(first,row,xx[:1],yy[:1],dd))
                    again=solve_summary(engine,xx,yy,64,method=='broad')
                    log(kind='reset',dtype=str(dtype),last=last,actor=actor,method=method,**compare(graph,again,xx,yy,dd))
                    del engine,single;gc.collect();torch.cuda.empty_cache()
                del broad,compact,tree;gc.collect();torch.cuda.empty_cache()
        del net;gc.collect();torch.cuda.empty_cache()
    # Exact terminal GPU checks exercise both global actors and graph replay,
    # independent of any neural extrapolation at synthetic swapped positions.
    for actor in (0,1):
        tree=SharedMassTree(d,t,62,actor,depth=None,shared_calls=True)
        x,y=data['x'][-4:].cuda(),data['y'][-4:].cuda()
        grouped=TerminalEngine(tree,4,graph=True,grouped=True)
        separate=TerminalEngine(tree,4,graph=False,grouped=False)
        one=grouped.run(x,y,128);two=separate.run(x,y,128)
        log(kind='terminal',actor=actor,max_value_error=max(float((aa-bb).abs().max()) for aa,bb in zip(one['values'],two['values'])),
            max_policy_error=float((one['policy']-two['policy']).abs().max()),gap_percent=one['gap_percent'].tolist())
        del grouped,separate,tree;gc.collect();torch.cuda.empty_cache()
    log(kind='complete',seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--panel',default='artifacts/pbs_plateau_20261114/B/panel.pt');main(p.parse_args())
