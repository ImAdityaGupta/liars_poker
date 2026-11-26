"""Finite production-shape gates; historical data used only for diagnostics."""
import os,sys,json,time,gc,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_representation import make_model
from scripts.pbs_sog import SOGSearch,BatchedSOGLeaf
from scripts.pbs_sog_v2_search import CapturingSearch
from scripts.pbs_sog_data import capture_frontier
from scripts.run_pbs_sog import history_for
OUT=Path('artifacts/pbs_sog_v2_gates_20261121');OUT.mkdir(exist_ok=True,parents=True)
def log(**v):
    print(json.dumps(v),flush=True)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
@torch.no_grad()
def main(a):
    d,t,c=setup();state=torch.load('artifacts/pbs_sog_20261120/checkpoint.pt',map_location='cpu',weights_only=False)
    net=make_model(d,t,c,dict(kind='augmented_density',baseline='call',width=512),state['model']).eval()
    rows=[r for r in state['replay'] if r['last']==10 and r['actor']==0][:16];del state
    assert len(rows)==16
    x=torch.stack([r['x'] for r in rows]).to(d.device);y=torch.stack([r['y'] for r in rows]).to(d.device)
    last=torch.full((16,),10,device=d.device)
    for dtype in (torch.float32,torch.float64):
        net=net.to(dtype);xx=x.to(dtype);yy=y.to(dtype);dd=d.to(dtype)
        leaf=BatchedSOGLeaf(net,last,0,16384)
        for seat in (0,1):
            leaf.slot=seat;got=leaf.value(xx,yy,seat)
            ref=net.nonterminal(last,xx,yy,0)[seat]*(yy@dd.T if seat==0 else xx@dd)
            err=float((got-ref).abs().max())
            torch.testing.assert_close(got,ref,rtol=3e-5 if dtype==torch.float32 else 1e-10,atol=2e-11 if dtype==torch.float32 else 1e-18)
            log(stage='feature_parity',dtype=str(dtype),seat=seat,max_cf_error=err)
        del leaf
    net=net.float();gc.collect();torch.cuda.empty_cache()
    seen=[];kw=dict(updates=64,passes=2,extra_edges=4096,selection_updates=16,terminal_cutoff=10)
    ref=SOGSearch(d,t,net,**kw).solve(history_for(10,0),x[:1],y[:1])
    new=CapturingSearch(d,t,net,**kw,on_iterate=lambda q,i:seen.extend(capture_frontier(q,32,0,sample_id=i))).solve(history_for(10,0),x[:1],y[:1])
    for seat in (0,1):
        torch.testing.assert_close(ref.p[seat],new.p[seat],rtol=0,atol=0)
        torch.testing.assert_close(ref.labels()[seat],new.labels()[seat],rtol=0,atol=0)
    assert len(seen)>0;log(stage='capture_parity',records=len(seen),bit_exact=True)
    del ref,new;gc.collect();torch.cuda.empty_cache()
    # Repeated real rows measure capacity only, never enter the training dataset.
    for batch in (16,32,64,128):
        try:
            xx=x.repeat((batch//16,1));yy=y.repeat((batch//16,1))
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            q=SOGSearch(d,t,net,updates=256,passes=2,extra_edges=4096).solve(history_for(10,0),xx,yy)
            seconds=time.perf_counter()-start
            log(stage='early_batch',batch=batch,seconds=seconds,pbs_per_second=batch/seconds,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            del q,xx,yy;gc.collect();torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            log(stage='oom',batch=batch);gc.collect();torch.cuda.empty_cache();break
    log(stage='passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        import subprocess
        with (OUT/'run.log').open('a') as f:q=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(q.pid)
    else:main(a)
