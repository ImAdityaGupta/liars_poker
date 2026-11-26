"""Matched fixed-tree label convergence for the coherent continuation model."""
import gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from collections import defaultdict
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_explicit_choice import ExplicitChoiceSearch
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.run_pbs_sog import atomic,history_for
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def main():
    d,t,c=setup();state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    groups=defaultdict(list)
    for r in torch.load(OUT/'matrix_cycles/queries_00.pt',map_location='cpu',weights_only=False):groups[r['last'],r['actor']].append(r)
    selected=[]
    for center in (3,17,37,58):
        key=min((k for k,v in groups.items() if len(v)>=4),key=lambda k:abs(k[0]-center))
        if key not in selected:selected.append(key)
    results=[]
    for key in selected:
        rows=groups[key][:8];x=torch.stack([r['x'] for r in rows]).to(d);y=torch.stack([r['y'] for r in rows]).to(d)
        q=ExplicitChoiceSearch(d,t,net,updates=16).solve(history_for(*key),x,y);tree=q.e.tree;del q;gc.collect();torch.cuda.empty_cache()
        e=FastExplicitChoiceEngine(tree,d,t,len(rows),net=net,graph=True);e.compile(x,y)
        mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1);weight=torch.cat((x*mass[0],y*mass[1]),1)/joint[:,None]/2
        values={};timing={};gaps={};start=time.perf_counter()
        for n in (32,128,512,2048):
            e.advance(n-int(e.counter));p,reach,v,br=e.inspect();torch.cuda.synchronize()
            values[n]=torch.cat([v[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)],1)
            gaps[n]=float((sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint).mean())
            timing[n]=time.perf_counter()-start
        for n in values:
            row=dict(last=key[0],actor=key[1],batch=len(rows),edges=tree.e,updates=n,seconds=timing[n],
                restricted_game_gap=gaps[n],weighted_head_rmse_to_2048=float(((values[n]-values[2048]).square()*weight).sum(1).mean().sqrt()),
                uniform_head_rmse_to_2048=float((values[n]-values[2048]).square().mean().sqrt()),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            results.append(row);print(json.dumps(row),flush=True)
            with (OUT/'matrix_budget_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        e.close();del e,values,timing,p,reach,v,br,x,y,tree
        gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'matrix_budget_summary.json',results)


if __name__=='__main__':main()
