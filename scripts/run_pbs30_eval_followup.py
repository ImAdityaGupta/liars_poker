"""Fixed round61 evaluation tuning, larger historical match, then D1 profiling."""
import os,sys,json,time,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs30_batched_eval import evaluate_batched
from scripts.run_pbs30 import atomic_json


def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(192)
    out=Path(a.out);base=json.loads((out/'summary.json').read_text());active=base['active'];rnd=active['round']
    def log(**kw):
        event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        print(json.dumps(event),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        atomic_json(out/'status.json',event)
    d,t,c=game30('cuda');net=new_model(d,t,c)
    net.load_state_dict(torch.load(out/f'round{rnd:04d}.pt',map_location='cuda',weights_only=False)['model']);net.chunk=65536
    search=Search(d,t,net,leaf_budget=262144)
    opponent='path:artifacts/cfr_plus_30_5090/cfr30_5090_lr1e4_fork_0210_20261006/1110m/average_policy'
    bench_path=out/'batched_eval_tuning.json'
    if not bench_path.exists():
        records=[]
        for batch in (64,256,1024):
            search.clear();log(kind='evaluation_tuning',batch=batch)
            result=evaluate_batched(search,512,1,max(256,batch),360,log,batch=batch,opponent=opponent)
            count=sum(s['games'] for s in result['seats'] if s)
            records.append(dict(batch=batch,games=count,seconds=result['seconds'],games_per_second=count/result['seconds']))
            atomic_json(out/'batched_eval_tuning_progress.json',records)
        eligible=[r for r in records if r['games']>=512]
        if not eligible:raise RuntimeError('No batch configuration completed enough games')
        best=max(eligible,key=lambda r:r['games_per_second'])['batch']
        atomic_json(bench_path,dict(records=records,selected=best));log(kind='evaluation_tuning_complete',records=records,selected=best)
    else:best=json.loads(bench_path.read_text())['selected']
    if a.tune_only:return
    def assess(label,op,games,batch,seconds,particles=128):
        if any(r['label']==label for r in base['evaluations']):return
        search.clear();log(kind='evaluation_start',label=label,games_per_seat=games,batch=batch)
        result=evaluate_batched(search,512,particles,games,seconds,log,batch=batch,opponent=op,seed=20571104)
        record=dict(round=rnd,training_seconds=active['training_seconds'],label=label,**result)
        base['evaluations'].append(record)
        atomic_json(out/f"evaluation_{len(base['evaluations']):03d}.json",record)
        atomic_json(out/'summary.json',base);log(kind='evaluation_complete',**record)
    assess('historical_30_batched_8192',opponent,8192,best,1800,1)
    assess('d1_batched_pruned_512','d1',512,64,1200,128)
    log(kind='evaluation_followup_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs30_20261104/main');p.add_argument('--tune-only',action='store_true')
    a=p.parse_args()
    try:main(a)
    except Exception:
        import traceback
        atomic_json(Path(a.out)/'status.json',dict(kind='evaluation_followup_failed',error=traceback.format_exc()))
        raise
