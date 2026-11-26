"""Bounded target-quality and batching screen on saved, real PBS inputs."""
import argparse, gc, json, os, sys, time, traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.chdir(Path(__file__).resolve().parents[1])
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_representation import make_model
from scripts.pbs_sog import SOGSearch, BatchedSOGLeaf
from scripts.run_pbs_sog import history_for

OUT=Path('artifacts/pbs_sog_v2_probe_20261121')
def log(**v):
    OUT.mkdir(parents=True,exist_ok=True);v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    print(json.dumps(v),flush=True)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    (OUT/'status.json').write_text(json.dumps(v))

@torch.no_grad()
def main(a):
    d,t,c=setup()
    checkpoint=torch.load('artifacts/pbs_sog_20261120/checkpoint.pt',map_location='cpu',weights_only=False)
    net=make_model(d,t,c,dict(kind='augmented_density',baseline='call',width=512),checkpoint['model']).eval()
    net.requires_grad_(False);replay=checkpoint['replay'];del checkpoint
    def solve(rows,updates,refresh,passes):
        x=torch.stack([r['x'] for r in rows]).to(d.device);y=torch.stack([r['y'] for r in rows]).to(d.device)
        last,actor=rows[0]['last'],rows[0]['actor']
        search=SOGSearch(d,t,net,updates=updates,passes=passes,extra_edges=4096,refresh=refresh,
                         progress=lambda v:log(stage='search',**v))
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        q=search.solve(history_for(last,actor),x,y);target=torch.cat(q.labels(),1)
        m0,m1=net.marginals(x,y);weights=torch.cat((m0,m1),1)/2
        pred=torch.cat(net.nonterminal(torch.full((len(rows),),last,device=d.device),x,y,actor),1)
        metrics=dict(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
            model_weighted_rmse=float(((pred-target).square()*weights).sum(1).mean().sqrt()),**{k:v for k,v in q.metrics.items() if k!='seconds'})
        target,weights=target.cpu(),weights.cpu();del q,x,y,pred;gc.collect();torch.cuda.empty_cache()
        return target,weights,metrics
    groups={}
    for r in replay:groups.setdefault((r['last'],r['actor']),[]).append(r)
    picked=[]
    for requested in (10,30,48):
        key=min((k for k,v in groups.items() if len(v)>=16),key=lambda k:abs(k[0]-requested)+2*k[1])
        if key not in picked:picked.append(key)
    for key in picked:
        rows=groups[key][:16]
        ref,w,meta=solve(rows,512,1,2);log(stage='reference',last=key[0],actor=key[1],batch=len(rows),**meta)
        for updates,refresh,passes in ((256,1,2),(256,4,2),(128,4,2),(256,1,0)):
            v,_,m=solve(rows,updates,refresh,passes)
            log(stage='quality',last=key[0],actor=key[1],batch=len(rows),budget=updates,refresh=refresh,passes=passes,
                weighted_difference=float(((v-ref).square()*w).sum(1).mean().sqrt()),
                unweighted_difference=float((v-ref).square().mean().sqrt()),**m)
        if key==picked[1]:
            v,_,m=solve(rows,1024,1,2)
            log(stage='stronger_reference',last=key[0],weighted_difference=float(((v-ref).square()*w).sum(1).mean().sqrt()),**m)
    key=min((k for k,v in groups.items() if len(v)>=128),key=lambda k:abs(k[0]-30)+2*k[1])
    for batch in (16,32,64,128):
        try:
            _,_,m=solve(groups[key][:batch],256,4,2)
            log(stage='batch_sweep',last=key[0],actor=key[1],batch=batch,**m)
        except torch.cuda.OutOfMemoryError:
            log(stage='batch_oom',batch=batch);gc.collect();torch.cuda.empty_cache();break
    # Confirm search's fused feature/value route matches training's route.
    rows=groups[picked[1]][:16];x=torch.stack([r['x'] for r in rows]).to(d.device);y=torch.stack([r['y'] for r in rows]).to(d.device)
    last=torch.full((len(x),),picked[1][0],device=d.device);actor=picked[1][1]
    leaf=BatchedSOGLeaf(net,last,actor,16384)
    for seat in (0,1):
        leaf.slot=seat;v=leaf.value(x,y,seat)
        ref=net.nonterminal(last,x,y,actor)[seat]*(y@d.T if seat==0 else x@d)
        torch.testing.assert_close(v,ref,rtol=2e-5,atol=1e-12)
    log(stage='feature_parity_passed')
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        import subprocess
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'probe.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps(dict(pid=q.pid)));sys.exit(0)
    try:main(a)
    except Exception:log(stage='failed',error=traceback.format_exc());raise
