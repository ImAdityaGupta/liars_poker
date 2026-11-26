"""Finite audit: exact CALL algebra, fixed-batch convergence, batch dependence."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf
from scripts.pbs_sog_call_search import DirectCallSearch,DirectCallLeaf
from scripts.pbs_sog import SOGSearch,BatchedSOGLeaf
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121/teacher_audit')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
@torch.no_grad()
def main(a):
    d,t,c=setup();net=model(d,t,c,'large');call=CallLeaf(net)
    rows=torch.load(OUT.parent/'labels.pt',map_location='cpu',weights_only=False);groups={}
    for r in rows:groups.setdefault((r['last'],r['actor']),[]).append(r)
    keys=[]
    for last in (20,38,52):
        key=min((k for k,v in groups.items() if len(v)>=8 and k not in keys),key=lambda k:abs(last-k[0]));keys.append(key)
    def run(key,cls,updates,n=8,extra_edges=4096):
        rr=groups[key][:n];x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        tic=time.perf_counter();q=cls(d,t,call,updates=updates,extra_edges=extra_edges).solve(history_for(*key),x,y)
        targets=torch.cat(q.labels(),1).cpu();w=torch.cat(net.marginals(x,y),1).cpu()/2
        policy=[p.cpu() for p in q.p];meta=dict(seconds=time.perf_counter()-tic,gap=q.metrics['entered_leaf_game_gap_mean'],edges=q.e.tree.e)
        avg=torch.cat([q.values[s][:,0]/(q.e.base[1]@d.T if s==0 else q.e.base[0]@d).clamp_min(1e-30) for s in (0,1)],1).cpu()
        meta['average_policy_vs_iterate_target_rmse']=float(((avg-targets).square()*w).sum(1).mean().sqrt())
        del q,x,y;gc.collect();torch.cuda.empty_cache();return targets,w,policy,meta
    key=keys[0];rr=groups[key][:8];x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
    for dtype in (torch.float32,torch.float64):
        net=net.to(dtype);ncall=CallLeaf(net);xx=x.to(dtype);yy=y.to(dtype);last=torch.full((len(x),),key[0],device=d.device)
        old=BatchedSOGLeaf(ncall,last,key[1],16384);new=DirectCallLeaf(ncall,last,key[1])
        for seat in (0,1):
            old.slot=seat;v=old.value(xx,yy,seat);w=new.value(xx,yy,seat)
            torch.testing.assert_close(v,w,rtol=3e-5 if dtype==torch.float32 else 1e-10,atol=2e-11 if dtype==torch.float32 else 1e-18)
            log(stage='direct_call_leaf',dtype=str(dtype),seat=seat,max_cf_error=float((v-w).abs().max()))
    net=net.float();call=CallLeaf(net);del old,new,ncall,x,y,xx,yy,v,w;gc.collect();torch.cuda.empty_cache()
    ref,weights,pp,m=run(key,SOGSearch,512);got,_,qq,n=run(key,DirectCallSearch,512)
    # Different floating-point paths may select differently among near-ties.
    diff=float(((ref-got).square()*weights).sum(1).mean().sqrt())
    assert diff<.002,(diff,m,n)
    log(stage='direct_call_search',last=key[0],reference=m,direct=n,weighted_target_difference=diff,speedup=m['seconds']/n['seconds'])
    for key in keys:
        reference,w,_,meta=run(key,DirectCallSearch,2048)
        torch.save(dict(target=reference,keys=[r['key'] for r in groups[key][:8]]),OUT/f'reference_{key[0]}_{key[1]}.pt')
        for budget in (128,512):
            v,_,_,m=run(key,DirectCallSearch,budget)
            log(stage='fixed_group_stability',last=key[0],actor=key[1],batch=len(v),updates=budget,reference_updates=2048,
                weighted_difference=float(((v-reference).square()*w).sum(1).mean().sqrt()),
                root_mean_abs_difference=float(((v-reference)[:,:len(d)]*w[:,:len(d)]*2).sum(1).abs().mean()),**m)
        if len(groups[key])>=16:
            wide,_,_,m=run(key,DirectCallSearch,512,16);same,ww,_,_=run(key,DirectCallSearch,512,8)
            log(stage='batch_composition',last=key[0],common_rows=8,small_batch=8,large_batch=16,
                weighted_difference=float(((same-wide[:8]).square()*ww).sum(1).mean().sqrt()))
        if key==keys[0]:
            deep,ww,_,mm=run(key,DirectCallSearch,512,8,extra_edges=16384)
            shallow,_,_,sm=run(key,DirectCallSearch,512,8)
            log(stage='growth_budget',last=key[0],base=sm,expanded=mm,
                weighted_difference=float(((deep-shallow).square()*ww).sum(1).mean().sqrt()),
                root_mean_abs_difference=float(((deep-shallow)[:,:len(d)]*ww[:,:len(d)]*2).sum(1).abs().mean()))
    log(stage='complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        import subprocess
        with (OUT/'run.log').open('a') as f:q=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(q.pid)
    else:
        try:main(a)
        except Exception:log(stage='failed',error=traceback.format_exc());raise
