"""Isolated sweep cases: an oversized CUDA graph cannot poison later cases."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json

def worker(a):
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_baseline_learning import HalfBroadSearch
    from scripts.pbs_simple_leaf_search import SimpleLeafEngine
    out=Path(a.out);torch.set_grad_enabled(False);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    torch.manual_seed(151599);d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    state=torch.load(out/'smoke/checkpoint.pt',map_location='cpu',weights_only=False);net.load_state_dict(state['model'],strict=False);del state
    last,batch=a.case;search=HalfBroadSearch(d,t,net,teacher=last==40);tree=search.tree(last,0)
    x=torch.rand(batch,len(d),device=d.device);x/=x.sum(-1,keepdim=True);y=x.roll(1,1)
    torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
    engine=SimpleLeafEngine(tree,net,batch,mode='learned',refresh=4,share_graph_pool=False) if tree.depth==2 else search._engine(last,0,batch)
    engine.run(x,y,8);torch.cuda.synchronize();setup=time.perf_counter()-tick
    tick=time.perf_counter();result=engine.run(x,y,64);torch.cuda.synchronize();elapsed=time.perf_counter()-tick
    assert all(bool(torch.isfinite(v).all()) for v in result['values'])
    record=dict(last=last,depth=tree.depth,batch=batch,seconds64=elapsed,pbs_per_second=batch/elapsed,
        setup_seconds=setup,peak_gib=torch.cuda.max_memory_allocated()/2**30,shared_graph_pool=False,grad_enabled=False)
    atomic_json(out/f'batch_case_nograd_{last}_{batch}.json',record);print(json.dumps(record),flush=True)

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    results=[];chosen={}
    for last,batches in [(0,(1,2,4,8)),(20,(4,8,16)),(36,(8,16,32,64)),(40,(1,2,4,8,16)),(48,(1,2,4,8,16,32,64))]:
        scores=[]
        for batch in batches:
            path=out/f'batch_case_nograd_{last}_{batch}.json'
            if not path.exists():
                with (out/f'batch_case_{last}_{batch}.log').open('w') as f:
                    code=subprocess.run([sys.executable,'-u',__file__,'--out',a.out,'--case',str(last),str(batch)],stdout=f,stderr=subprocess.STDOUT,timeout=240).returncode
                if code!=0:
                    message=(out/f'batch_case_{last}_{batch}.log').read_text()
                    if 'out of memory' in message.lower():
                        print(json.dumps(dict(last=last,batch=batch,oom=True)),flush=True);break
                    raise RuntimeError(message[-3000:])
            record=json.loads(path.read_text());results.append(record);scores.append(record);print(json.dumps(record),flush=True)
        if not scores:raise RuntimeError(f'No successful batch at{last}')
        peak=max(v['pbs_per_second'] for v in scores)
        chosen[f'{scores[0]["depth"]}:{last}']=min(v['batch'] for v in scores if v['pbs_per_second']>=.95*peak)
        atomic_json(out/'batch_tuning.json',dict(results=results,chosen=chosen))
    print(json.dumps(dict(complete=True,chosen=chosen)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--case',type=int,nargs=2);a=p.parse_args()
    worker(a) if a.case else main(a)
