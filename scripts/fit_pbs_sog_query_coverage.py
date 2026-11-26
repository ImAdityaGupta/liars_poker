"""Finite targeted-data test using actual opening inference inputs.

The teacher is unchanged (analytical CALL leaves). New examples include the
zero-joint/nonzero-counterfactual inputs and rare positive-reach queries. No
evaluation opponent supplies any training example or label.
"""
import argparse,collections,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf,FitData,fit,save_model,diverse_rows
from scripts.pbs_sog_call_search import DirectCallSearch
from scripts.run_pbs_sog import history_for,atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'query_coverage_fit_status.json',v)
    with (OUT/'query_coverage_fit_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def main(a):
    d,t,c=setup()
    original=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    base=original+torch.load(OUT/'expanded_labels.pt',map_location='cpu',weights_only=False)
    keys={r['key'] for r in base}
    candidates=[r for r in torch.load(OUT/'query_coverage_candidates.pt',map_location='cpu',weights_only=False) if r['key'] not in keys]
    rows=diverse_rows(candidates,min(a.labels,len(candidates)),seed=29)
    save(OUT/'query_coverage_selected.pt',rows)
    log(stage='selected',n=len(rows),sources=dict(collections.Counter(r['source'] for r in rows)),
        claims=dict(collections.Counter(r['last'] for r in rows)))
    path=OUT/'query_coverage_labels.pt';new=torch.load(path,map_location='cpu',weights_only=False) if path.exists() else []
    done={r['key'] for r in new};groups=collections.defaultdict(list)
    for r in rows:
        if r['key'] not in done:groups[r['last'],r['actor']].append(r)
    net=model(d,t,c,'small');call=CallLeaf(net);start=time.perf_counter()
    for key,rr in sorted(groups.items()):
        for begin in range(0,len(rr),32):
            bb=rr[begin:begin+32];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
            tic=time.perf_counter()
            with torch.no_grad():
                q=DirectCallSearch(d,t,call,updates=128).solve(history_for(*key),x,y);budget=128
                if q.metrics['entered_leaf_game_gap_mean']>.01:
                    del q;gc.collect();torch.cuda.empty_cache()
                    q=DirectCallSearch(d,t,call,updates=512).solve(history_for(*key),x,y);budget=512
                target=q.labels();assert all(torch.isfinite(v).all() and v.abs().max()<=1.001 for v in target)
                for i,r in enumerate(bb):new.append(dict(r,v0=target[0][i].cpu(),v1=target[1][i].cpu(),teacher_updates=budget))
            save(path,new);log(stage='labels',completed=len(new),requested=len(rows),last=key[0],actor=key[1],batch=len(bb),
                updates=budget,seconds=time.perf_counter()-tic,gap=q.metrics['entered_leaf_game_gap_mean'])
            del q,target,x,y;gc.collect();torch.cuda.empty_cache()
    log(stage='labels_complete',n=len(new),seconds=time.perf_counter()-start)
    data=FitData(net,base+new)
    old_valid=data.valid[data.valid<len(original)]
    new_valid=data.valid[data.valid>=len(base)]
    assert len(new_valid)>0 and len(old_valid)==207
    for tag in ('small_211101','small_expanded_211101','large_expanded_211101'):
        state=torch.load(OUT/f'{tag}.pt',map_location='cpu',weights_only=False);m=model(d,t,c,state['arch'],state=state['model'])
        log(stage='before',model=tag,original_valid=data.metrics(m,old_valid),query_valid=data.metrics(m,new_valid))
        del m;gc.collect();torch.cuda.empty_cache()
    del net,call;gc.collect();torch.cuda.empty_cache()
    for arch in a.archs.split(','):
        net=model(d,t,c,arch,211101)
        def event(**v):log(arch=arch,original_valid=data.metrics(net,old_valid),query_valid=data.metrics(net,new_valid),**v)
        fit(net,data,8000,log=event)
        save_model(OUT/f'{arch}_coverage_211101.pt',net,arch,rows=len(data.rows),valid=data.metrics(net,old_valid),query_valid=data.metrics(net,new_valid))
        del net;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',type=int,default=1024);p.add_argument('--archs',default='small')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
