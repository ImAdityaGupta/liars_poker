"""Finite cheaper-data experiment, retaining the original held-out labels."""
import argparse,collections,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf,FitData,fit,save_model
from scripts.pbs_sog_call_search import DirectCallSearch
from scripts.run_pbs_sog import history_for,atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'expanded_status.json',v)
    with (OUT/'expanded_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def main(a):
    if a.launch:
        import subprocess
        with (OUT/'expanded.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    d,t,c=setup();base=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    newpath=OUT/'expanded_labels.pt';new=torch.load(newpath,map_location='cpu',weights_only=False) if newpath.exists() else []
    pending=torch.load('artifacts/pbs_sog_cold_20261121/checkpoint.pt',map_location='cpu',weights_only=False)['pending']
    keys={r['key'] for r in base+new};groups=collections.defaultdict(list)
    for r in pending:
        if r['key'] not in keys:groups[r['last'],r['actor']].append(r)
    net=model(d,t,c,'small');call=CallLeaf(net);start=time.perf_counter();batches=0
    if not a.fit_only:
        for key,rows in sorted(groups.items(),key=lambda kv:-len(kv[1])):
            for begin in range(0,len(rows),32):
                if time.perf_counter()-start>a.minutes*60:break
                bb=rows[begin:begin+32];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
                tic=time.perf_counter()
                with torch.no_grad():
                    q=DirectCallSearch(d,t,call,updates=128).solve(history_for(*key),x,y)
                    budget=128
                    if q.metrics['entered_leaf_game_gap_mean']>.01:
                        del q;gc.collect();torch.cuda.empty_cache()
                        q=DirectCallSearch(d,t,call,updates=512).solve(history_for(*key),x,y);budget=512
                    targets=q.labels();assert all(torch.isfinite(v).all() and v.abs().max()<=1.001 for v in targets)
                    for i,r in enumerate(bb):new.append(dict(r,v0=targets[0][i].cpu(),v1=targets[1][i].cpu(),teacher_updates=budget))
                elapsed=time.perf_counter()-tic;batches+=1
                save(newpath,new)
                log(stage='new_labels',count=len(new),batch=len(bb),last=key[0],actor=key[1],updates=budget,
                    seconds=elapsed,elapsed=time.perf_counter()-start,gap=q.metrics['entered_leaf_game_gap_mean'])
                del q,x,y,targets;gc.collect();torch.cuda.empty_cache()
            if time.perf_counter()-start>a.minutes*60:break
    log(stage='label_expansion_complete',new=len(new),total=len(base)+len(new),seconds=time.perf_counter()-start)
    data=FitData(net,base+new);fixed=data.valid[data.valid<len(base)];assert len(fixed)==207
    del net,call;gc.collect();torch.cuda.empty_cache()
    for arch in ('small','large'):
        for seed in (211101,211102):
            net=model(d,t,c,arch,seed);tag=f'{arch}_expanded_{seed}'
            if (OUT/f'{tag}.pt').exists():continue
            def event(**v):log(arch=arch,seed=seed,fixed_valid=data.metrics(net,fixed),**v)
            fit(net,data,8000,log=event)
            save_model(OUT/f'{tag}.pt',net,arch,seed=seed,rows=len(data.rows),valid=data.metrics(net,fixed))
            del net;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--minutes',type=float,default=20);p.add_argument('--fit-only',action='store_true')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
