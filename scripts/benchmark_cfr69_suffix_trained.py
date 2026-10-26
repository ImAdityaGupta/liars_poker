"""Full-capacity GPU batch sweep after the policy has moved away from B."""
import argparse,gc,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_cfr69_neural_suffix import recipe,attach
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.training.average_policy_refit import atomic_json

ap=argparse.ArgumentParser()
for n in ('b','m','r','checkpoint','out'):ap.add_argument('--'+n,type=Path,required=True)
a=ap.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
tmp=Path('/dev/shm')/f'suffix_benchmark_{os.getpid()}.pt'
subprocess.run(['zstd','-dq','-f',str(a.checkpoint),'-o',str(tmp)],check=True)
state=torch.load(tmp,map_location='cpu',weights_only=False);tmp.unlink()
t=make_trainer(recipe());attach(t,a.b,a.m,a.r)
for net,weights in zip(t.regret_nets,state['regret_nets']):net.load_state_dict(weights)
t.iteration=state['iteration']+1;del state
tr=GPUDeepCFRPlusTraverser(t);results=[]
for batch in (8192,16384,32768,65536,131072):
    for seat in (0,1):
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            start=time.perf_counter()
            for rep in range(2):res=tr.run_traversals(seat,batch,commit_records=False)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)/2
            row=dict(batch=batch,seat=seat,seconds=elapsed,edges=res['sampled_claim_edges'],
                     edges_per_s=res['sampled_claim_edges']/elapsed,gib=torch.cuda.max_memory_allocated()/1024**3)
        except torch.cuda.OutOfMemoryError:
            row=dict(batch=batch,seat=seat,oom=True);gc.collect();torch.cuda.empty_cache()
        results.append(row);print(json.dumps(row),flush=True)
        atomic_json(a.out,dict(results=results))
