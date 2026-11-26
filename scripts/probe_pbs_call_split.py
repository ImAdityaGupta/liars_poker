"""Finite structural numerical comparison on the previously failing B12 PBSs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_target_budget_diagnostic import solve_summary,write_json
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_call_split_diagnostic import CallSplitBroad,CallSplitCompact


class FloatTrunk(torch.nn.Module):
    def __init__(self,net):super().__init__();self.net=net.float()
    def forward(self,x):return self.net(x.float()).to(x.dtype)


class ZeroTrunk(torch.nn.Module):
    def __init__(self,width):super().__init__();self.width=width
    def forward(self,x):return x.new_zeros((len(x),self.width))


@torch.no_grad()
def main(a):
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    package=torch.load('artifacts/pbs_plateau_20261114/B/panel.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda');data=package['data'];ids=package['groups'][3]['rows'][:4]
    records=[];start=time.perf_counter()
    cases={'float32_plain':(torch.float32,'plain'),'float32_split':(torch.float32,'split'),
           'float64_plain':(torch.float64,'plain'),'float64_split':(torch.float64,'split'),
           'mixed_split':(torch.float64,'mixed_split'),'float32_zero':(torch.float32,'zero_split')}
    for case in a.cases:
        dtype,variant=cases[case]
        dd,tt=d.to(dtype),t.to(dtype)
        net=make_model(d,t,c,package['model_config'],package['model']).to(dtype).eval()
        if variant=='mixed_split':net.trunk=FloatTrunk(net.trunk)
        if variant=='zero_split':net.trunk=ZeroTrunk(net.raw_width)
        for actor in (0,1):
            x,y=data['x'][ids].cuda().to(dtype),data['y'][ids].cuda().to(dtype)
            if actor:x,y=y,x
            last=int(data['last'][ids[0]]);tree=SharedMassTree(dd,tt,last,actor,depth=2,shared_calls=True)
            broad,compact=(BroadAvgEngine,RepresentationEngine) if variant=='plain' else (CallSplitBroad,CallSplitCompact)
            outputs={};times={}
            for key,cls,n in (('broad',broad,4),('compact',compact,4),('single',compact,1)):
                engine=cls(tree,net,n,refresh=1,graph=True,stable_numerics=True)
                s=time.perf_counter();outputs[key]=solve_summary(engine,x[:n],y[:n],a.updates,key=='broad')
                torch.cuda.synchronize();times[key]=time.perf_counter()-s
                del engine;gc.collect();torch.cuda.empty_cache()
            for kind,left,right,n in (('implementation','broad','compact',4),('batch','single','compact',1)):
                p,q=outputs[left],outputs[right]
                v=(p['values'][:n]-q['values'][:n]).abs()
                m0=x[:n]*(y[:n]@dd.T);m0/=m0.sum(1,keepdim=True)
                m1=y[:n]*(x[:n]@dd);m1/=m1.sum(1,keepdim=True)
                weights=torch.stack((m0,m1),1).cpu()
                records.append(dict(variant=variant,dtype=str(dtype),actor=actor,kind=kind,updates=a.updates,
                    value_max=float(v.max()),value_rmse=float((v.square()*weights).sum((1,2)).mean().div(2).sqrt()),
                    policy_max=float((p['policy'][:n]-q['policy'][:n]).abs().max()),seconds=times))
                print(json.dumps(records[-1]),flush=True)
            write_json(a.out,dict(records=records,seconds=time.perf_counter()-start))
        del net;gc.collect();torch.cuda.empty_cache()
    write_json(a.out,dict(records=records,seconds=time.perf_counter()-start,status='complete'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--updates',type=int,default=64)
    p.add_argument('--cases',nargs='+',default=['float32_plain','float32_split','float64_plain','float64_split','mixed_split'])
    main(p.parse_args())
