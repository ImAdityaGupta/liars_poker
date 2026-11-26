"""First bounded target-stability/cold-capacity screen. Stages are reusable."""
import argparse,collections,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf,diverse_rows,label_rows,FitData,fit,save_model
from scripts.pbs_sog import SOGSearch
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def note(s):
    with REPORT.open('a',encoding='utf8') as f:f.write('\n\n### '+time.strftime('%H:%M UTC',time.gmtime())+'\n\n'+s+'\n')
@torch.no_grad()
def parity(d,t,c,rows):
    net=model(d,t,c,'large');fast=CallLeaf(net)
    pick=min(rows,key=lambda r:abs(r['last']-20));bb=[r for r in rows if (r['last'],r['actor'])==(pick['last'],pick['actor'])][:8]
    x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d);results=[]
    for name,n in [('full_zero_network',net),('analytic_call',fast)]:
        tic=time.perf_counter();q=SOGSearch(d,t,n,updates=256).solve(history_for(pick['last'],pick['actor']),x,y)
        results.append(([v.cpu() for v in q.p],[v.cpu() for v in q.labels()],time.perf_counter()-tic));del q;gc.collect();torch.cuda.empty_cache()
    for k in (0,1):
        for seat in (0,1):torch.testing.assert_close(results[0][k][seat],results[1][k][seat],rtol=0,atol=0)
    log(stage='call_parity',bit_exact=True,batch=len(bb),last=pick['last'],neural_seconds=results[0][2],analytic_seconds=results[1][2],speedup=results[0][2]/results[1][2])
    return net,fast
def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        import subprocess
        with (OUT/'run.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)));return
    d,t,c=setup();saved=torch.load('artifacts/pbs_sog_cold_20261121/checkpoint.pt',map_location='cpu',weights_only=False)
    rows=diverse_rows(saved['pending'],a.rows);del saved
    log(stage='dataset_selection',rows=len(rows),histories=len({r['history'] for r in rows}),plies=dict(collections.Counter(r['ply'] for r in rows)))
    if a.stage in ('all','labels'):
        net,fast=parity(d,t,c,rows)
        if not (OUT/'labels.pt').exists():
            data,seconds=label_rows(d,t,fast,rows,updates=512,log=log)
            torch.save(data,OUT/'labels.pt');log(stage='labels_complete',rows=len(data),seconds=seconds)
        else:data=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
        probes=diverse_rows(data,96,seed=29)
        for updates in (128,2048):
            path=OUT/f'stability_{updates}.pt'
            if path.exists():test=torch.load(path,map_location='cpu',weights_only=False)
            else:
                test,seconds=label_rows(d,t,fast,probes,updates=updates,log=log);torch.save(test,path)
            reference={r['key']:r for r in data};differences=collections.defaultdict(list)
            for r in test:
                ref=reference[r['key']];x=r['x'][None].to(d);y=r['y'][None].to(d)
                with torch.no_grad():w=torch.cat(net.marginals(x,y),1)[0].cpu()/2
                delta=torch.cat((r['v0']-ref['v0'],r['v1']-ref['v1'])).square()
                differences['all'].append(float((delta*w).sum()))
                differences['early' if r['ply']<=4 else 'later'].append(float((delta*w).sum()))
            log(stage='target_stability',updates=updates,reference=512,weighted_difference={k:float(np.mean(v)**.5) for k,v in differences.items()})
        del net,fast;gc.collect();torch.cuda.empty_cache()
    if a.stage in ('all','fit'):
        rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False);net=model(d,t,c,'small');cache=FitData(net,rows);del net
        for arch in ('linear','small','large'):
            for seed in (211101,211102):
                tag=f'{arch}_{seed}';path=OUT/f'{tag}.pt'
                if path.exists():continue
                net=model(d,t,c,arch,seed);params=sum(p.numel() for p in net.parameters())
                fit(net,cache,a.steps,log=lambda **v:log(arch=arch,seed=seed,parameters=params,**v))
                save_model(path,net,arch,seed=seed,steps=a.steps,valid=cache.metrics(net))
                del net;gc.collect();torch.cuda.empty_cache()
        log(stage='fit_screen_complete')
    log(stage='complete',command=a.stage)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--stage',choices=['all','labels','fit'],default='all')
    p.add_argument('--rows',type=int,default=1024);p.add_argument('--steps',type=int,default=8000)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
