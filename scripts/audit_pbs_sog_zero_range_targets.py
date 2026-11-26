"""Measure the off-support frontier-average convention on saved actual PBSs."""
import gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine,FastExplicitChoiceSearch
from scripts.pbs_sog_counterfactual_choice import CounterfactualChoiceEngine
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

@torch.no_grad()
def main():
    d,t,c=setup();state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    pool=torch.load(OUT/'matrix_cycles/queries_00.pt',map_location='cpu',weights_only=False)
    keys=sorted({(r['last'],r['actor']) for r in pool});out=[]
    for center in (17,37):
        key=min(keys,key=lambda k:abs(k[0]-center));rows=[r for r in pool if (r['last'],r['actor'])==key][:8]
        x=torch.stack([r['x'] for r in rows]).to(d);y=torch.stack([r['y'] for r in rows]).to(d)
        q=FastExplicitChoiceSearch(d,t,net,updates=16).solve(history_for(*key),x,y)
        tree=q.e.tree;del q;gc.collect();torch.cuda.empty_cache();values=[];seconds=[]
        for cls in (FastExplicitChoiceEngine,CounterfactualChoiceEngine):
            begin=time.perf_counter();e=cls(tree,d,t,len(rows),net=net,graph=True);e.compile(x,y);e.advance(128)
            p,r,v,br=e.inspect();mass=(y@d.T,x@d)
            values.append(torch.cat([v[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)],1).cpu())
            seconds.append(time.perf_counter()-begin);e.close();del e,p,r,v,br;gc.collect();torch.cuda.empty_cache()
        joint=(x*(y@d.T)).sum(1);weight=torch.cat((x*(y@d.T),y*(x@d)),1)/joint[:,None]/2
        error=values[1]-values[0];off=torch.cat((x==0,y==0),1).cpu()
        row=dict(last=key[0],actor=key[1],batch=len(rows),seconds=seconds,
            zero_own_fraction=float(off.float().mean()),uniform_head_rmse=float(error.square().mean().sqrt()),
            posterior_head_rmse=float((error.square()*weight.cpu()).sum(1).mean().sqrt()),
            off_support_max_error=float(error[off].abs().max()) if off.any() else 0.,
            on_support_max_error=float(error[~off].abs().max()),
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        assert row['posterior_head_rmse']<1e-4,'Positive-support behavior changed materially'
        out.append(row);print(json.dumps(row),flush=True);atomic(OUT/'zero_range_target_audit.json',out)
if __name__=='__main__':main()
