"""Actual archived and current solver parity before overnight evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_matrix_extension import prepare_legacy,make_agent,sha
from scripts.pbs_general_block_response import observe_uniform,observe_gsg,clear
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_recursive_growth import FullHandRows
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_own_d1_20261119')

@torch.no_grad()
def main():
    d,t,c=setup();prepare_legacy();checks=[]
    for tag in ('HALF0','A011'):
        agent=make_agent(tag,d,t,c,{},smoke=True)
        for requested,actor in ((35,0),(51,1)):
            last,x,y=rows(requested,2,d.device);T=4;draws=torch.tensor([2,4],device=d.device)
            got=observe_uniform(agent,last,actor,x,y,draws)
            with agent.mode():actual=agent.solve(last,actor,x,y,T,draws=draws,values=False,trace=True)
            tr=agent.tree(last,actor);p=actual['trace'].reshape(T,2,tr.e,len(d));b=actual['belief_trace'].reshape_as(p)
            reach=tr.reaches(p.reshape(T*2,tr.e,len(d)),torch.ones(T*2,len(d),device=d.device),torch.ones(T*2,len(d),device=d.device))
            own=torch.where((tr.actors[tr.parent]==0)[None,:,None],reach[0][:,tr.parent],reach[1][:,tr.parent]).reshape_as(p)
            expected=(p*own*torch.arange(1,T+1,device=d.device)[:,None,None,None]).sum(0)/(T*(T+1)/2)
            exactp=p[draws-1,torch.arange(2,device=d.device)];exactb=b[draws-1,torch.arange(2,device=d.device)]
            errors=[]
            for a,z in ((got.mean,expected.cpu()),(got.sampled,exactp.cpu()),(got.belief,exactb.cpu())):
                errors.append(float((a-z).abs().max()));torch.testing.assert_close(a,z,atol=2e-6,rtol=2e-5)
            row=dict(target=tag,last=last,actor=actor,errors=errors,passed=True);checks.append(row);print(json.dumps(row),flush=True)
            del actual,p,b,reach,own,expected,got;clear(agent);gc.collect();torch.cuda.empty_cache()
        del agent
    # Real 512-update recipe, selected iterate 247; no shorter growth schedule.
    g=GSGSearch(d,t);last,x,y=rows(50,1,d.device);root=1|(1<<last)
    packet,_=observe_gsg(g,root,x,y,torch.tensor([247]),moments=False)
    actual=g.sampled_block(last,0,x,y,512,247)
    for field,key in (('sampled','policy'),('belief','belief')):
        expected=FullHandRows(actual['tree'],actual[key],actual['mapping'],d,t,x,y).rows(range(actual['tree'].e)).cpu()
        value=getattr(packet,field);error=float((value-expected).abs().max())
        torch.testing.assert_close(value,expected,atol=0,rtol=0)
        checks.append(dict(target='GSG',field=field,error=error,passed=True))
    atomic_json(OUT/'gpu_validation.json',dict(passed=True,checks=checks,
        code={p:sha('scripts/'+p) for p in ('pbs_general_block_response.py','pbs_general_d1_eval.py')},
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    print(json.dumps(dict(passed=True,checks=checks)),flush=True)

if __name__=='__main__':main()
