"""Matched full-search cost of source and selected model; no learning."""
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
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(9241)
    d,t,c=game55('cuda');s=torch.load(a.source,map_location='cpu',weights_only=False)
    source=SeatValue(d,t,c).cuda().eval();source.load_state_dict(s['model']);del s
    s=torch.load(a.model,map_location='cpu',weights_only=False)
    candidate=make_model(d,t,c,s['model_config'],s['model']).eval();del s
    rows=[]
    with torch.no_grad():
        for last,batch in ((8,8),(30,16),(52,128)):
            tree=SharedMassTree(d,t,last,0,depth=2)
            x=torch.rand(batch,len(d),device='cuda');y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
            row=dict(last=last,batch=batch)
            for name,kind,net in [('source',AvgEngine,source),('candidate',RepresentationEngine,candidate)]:
                engine=kind(tree,net,batch,values=True,graph=True,refresh=4);engine.run(x,y,32)
                times=[]
                for _ in range(3):
                    torch.cuda.synchronize();start=time.perf_counter();engine.run(x,y,256);torch.cuda.synchronize();times.append(time.perf_counter()-start)
                row[name+'_seconds']=min(times)
                del engine;gc.collect();torch.cuda.empty_cache()
            row['candidate_over_source']=row['candidate_seconds']/row['source_seconds'];rows.append(row)
            atomic_json(Path(a.out),dict(rows=rows));print(json.dumps(row),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='artifacts/pbs55_representation_source_20261110/checkpoint.pt')
    p.add_argument('--model',default='artifacts/pbs55_representation_screen_20261110/warm_augmented_density_s101.pt')
    p.add_argument('--out',default='artifacts/pbs55_representation_screen_20261110/matched_cost.json');main(p.parse_args())
