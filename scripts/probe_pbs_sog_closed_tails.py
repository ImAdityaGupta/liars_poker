"""Topology costs, then finite exact-CALL timing for closed short tails."""
import argparse,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from scripts.pbs_sog_closed_tails import close_extensions,TailCallSearch
from scripts.pbs_rectangular_search import topology_spec
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'closed_tails_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def main(a):
    for last in (-1,20,40):
        for tail in (0,2,4,6,8):
            ex=close_extensions(69,last,0,2,(),tail);raw=topology_spec(69,last,0,2,ex)
            log(stage='topology',last=last,tail=tail,nodes=len(raw[0]),edges=len(raw[3]),frontiers=len(raw[6]))
    if a.cpu:return
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_learning_lab import model,CallLeaf
    d,t,c=setup();net=CallLeaf(model(d,t,c,'small'));x=d.new_full((1,len(d)),1/len(d))
    for tail in (0,4,6):
        with torch.no_grad():
            q=TailCallSearch(d,t,net,tail=tail,updates=256).solve(0,x,x)
            log(stage='opening_timing',tail=tail,**q.metrics)
        del q;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');main(p.parse_args())
