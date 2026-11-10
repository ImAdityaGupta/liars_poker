"""Local-search throughput sweep and source-contract comparison for finalists."""
import os,sys,time,json,gc,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import AvgEngine
from scripts.pbs_representation import make_model
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json


def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(8821)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    d,t,c=game55('cuda');state=torch.load(a.model,map_location='cpu',weights_only=False)
    net=make_model(d,t,c,state['model_config'],state['model']).eval();del state;rows=[]
    with torch.no_grad():
        if a.source_check:
            source=torch.load(a.source,map_location='cpu',weights_only=False)
            old=SeatValue(d,t,c).cuda().eval();old.load_state_dict(source['model'])
            base=make_model(d,t,c,dict(kind='base',baseline='call')).eval();base.trunk.load_state_dict(old.trunk.state_dict())
            for actor in (0,1):
                tree=SharedMassTree(d,t,30,actor,depth=2);x=d.new_full((2,len(d)),1/len(d));y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
                e0=AvgEngine(tree,old,2,values=True,graph=True,refresh=4)
                e1=RepresentationEngine(tree,base,2,values=True,graph=True,refresh=4)
                p=e0.run(x,y,128);q=e1.run(x,y,128)
                diff=max(float((p[k]-q[k]).abs().max()) for k in ('sampled_policy','belief_policy'))
                assert diff<3e-5,('source contract',actor,diff)
                rows.append(dict(source_check=True,actor=actor,max_policy_difference=diff))
                del e0,e1,tree,p,q
            del source,old,base;gc.collect();torch.cuda.empty_cache()
        for last,batches in ((8,[4,8,16,32,64,128]),(30,[8,16,32,64,128,256]),(52,[32,64,128,256,512,1024])):
            tree=SharedMassTree(d,t,last,0,depth=2)
            for batch in batches:
                engine=None;r=None
                try:
                    torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
                    engine=RepresentationEngine(tree,net,batch,values=True,graph=True,refresh=4)
                    x=torch.rand(batch,len(d),device='cuda');y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
                    engine.run(x,y,8);torch.cuda.synchronize();setup=time.perf_counter()-begin
                    samples=[]
                    for _ in range(2):
                        start=time.perf_counter();r=engine.run(x,y,64);torch.cuda.synchronize();samples.append(time.perf_counter()-start)
                    assert all(bool(torch.isfinite(v).all()) for v in r['values'])
                    elapsed=min(samples)
                    row=dict(last=last,batch=batch,seconds=elapsed,ms_root_update=1000*elapsed/batch/64,
                        setup_seconds=setup,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    rows.append(row);print(json.dumps(row),flush=True)
                except torch.cuda.OutOfMemoryError:
                    rows.append(dict(last=last,batch=batch,oom=True));break
                finally:
                    del engine,r;gc.collect();torch.cuda.empty_cache()
                atomic_json(out,dict(model=a.model,rows=rows))
                if rows[-1].get('peak_gib',0)>24:break
        selected=[]
        for last in (8,30,52):
            group=[r for r in rows if r.get('last')==last and not r.get('oom') and r['peak_gib']<24]
            selected.append(min(group,key=lambda r:r['ms_root_update'])['batch'])
        atomic_json(out,dict(model=a.model,rows=rows,selected_batches=selected,
            selection_rule='Fastest measured throughput below24GiB; adapt down to actual cohort size'))
        print(json.dumps(dict(selected_batches=selected)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    p.add_argument('--source-check',action='store_true');p.add_argument('--source',default='artifacts/pbs55_representation_source_20261110/checkpoint.pt')
    main(p.parse_args())
