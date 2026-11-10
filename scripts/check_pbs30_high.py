import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs18_core import normalize

@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(192);torch.set_float32_matmul_precision('high')
    d,t,c=game30('cuda');net=new_model(d,t,c);torch.nn.init.normal_(net.trunk[-1].weight,std=.005)
    rows=[]
    for chunk in (8192,32768,65536):
        net.chunk=chunk
        for budget in (65536,262144,524288):
            search=Search(d,t,net,leaf_budget=budget);b=search.batch(8,0)
            x=normalize(torch.rand(b,35,device='cuda'));y=normalize(torch.rand_like(x));draw=torch.full((b,),32,device='cuda')
            try:
                torch.cuda.reset_peak_memory_stats();search.solve(8,0,x,y,32,draw)
                torch.cuda.synchronize();start=time.perf_counter();search.solve(8,0,x,y,32,draw);torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                row=dict(precision='high',leaf_budget=budget,inference_chunk=chunk,batch=b,seconds=elapsed,
                         roots_per_second=b/elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                rows.append(row);print(json.dumps(row),flush=True)
            except torch.cuda.OutOfMemoryError:print(json.dumps(dict(oom=True,chunk=chunk,budget=budget)),flush=True)
            search.clear();del search,x,y,draw
    path=Path('artifacts/pbs30_20261104/tuning.json');old=json.loads(path.read_text())
    best=max(rows,key=lambda r:r['roots_per_second']);old.update(high_sweep=rows,selected=best)
    path.write_text(json.dumps(old,indent=2));print(json.dumps(dict(selected=best)),flush=True)

main()
