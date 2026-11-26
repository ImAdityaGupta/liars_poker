"""Full-budget repeated-query comparison of original and optimized services."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import torch
from scripts.benchmark_pbs_block_d1 import setup,rows
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_general_block_response import GeneralPopulation,Topology
from scripts.pbs_fast_query_population import FastPopulation
from scripts.run_pbs_general_d1 import chosen_batch
from scripts.pbs_matrix_extension import sha
OUT=Path('artifacts/pbs_own_d1_20261119/optimization')

def log(**r):
    r['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'fast_queries.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)

def population(cls,agent,root,x,y,topo,extensions,batch):
    pop=cls(agent,0,SimpleNamespace(topology=topo),[247,383],particles=2,batch=batch,gsg=isinstance(agent,GSGSearch))
    for i in range(2):
        pop.states[root,i]=(x[i:i+1].cpu(),y[i:i+1].cpu(),torch.ones(len(agent.d),dtype=torch.float64))
        pop.plans[root,i]=(topo,extensions[i] if extensions else None)
    if cls is FastPopulation:pop.configure_fast(width=2)
    return pop

@torch.no_grad()
def main():
    d,t,c=setup();prepare_legacy();checks=[]
    cases=[('GSG',35,0),('GSG',50,0),('A011',20,0),('A011',35,0),('A011',50,0),('A011',50,1),('HALF0',35,0),('HALF0',50,0),('HALF0',66,0)]
    if '--terminal-only' in sys.argv:
        cases=[('HALF0',66,0)]
        checks=json.loads((OUT/'fast_query_gate.json').read_text())['checks']
    for tag,requested,actor in cases:
        last,x,y=rows(requested,2,d.device);root=(1<<last)|1|(2 if actor else 0)
        if requested>=60:last=requested;root=(1<<last)|1|(2 if actor else 0)
        agent=GSGSearch(d,t) if tag=='GSG' else make_agent(tag,d,t,c,{})
        extensions=[];topos=[]
        if tag=='GSG':
            for i in range(2):
                engine,_,_,_,metrics=agent.prepare(last,0,x[i:i+1],y[i:i+1]);topos.append(Topology(engine.tree));extensions.append(metrics['extensions']);del engine
        else:topos=[Topology(agent.tree(last,actor))]*2
        batch=1 if tag=='GSG' else chosen_batch(tag,agent)
        populations=[population(cls,agent,root,x,y,topos[0],extensions,batch) for cls in (GeneralPopulation,FastPopulation)]
        for pop in populations:
            for i in range(2):pop.plans[root,i]=(topos[i],extensions[i] if extensions else None)
        timings=[];expected=[];errors={name:0. for name in ('mean','sampled','belief')}
        for which,pop in enumerate(populations):
            start=time.perf_counter()
            for phase in range(2):
                needs={}
                for i,topo in enumerate(topos):
                    if phase==0:node=0
                    else:
                        # A distinct later decision in this same committed block.
                        depth=min(2,max(m.bit_count() for m in topo.masks)-1)
                        candidates=[j for j,m in enumerate(topo.masks) if m.bit_count()==depth and topo.degree[j]]
                        node=candidates[len(candidates)//2] if candidates else 0
                    needs[root,i]=topo.outgoing(node)
                pop.fill(needs)
                got=[pop.rows(root,i,needs[root,i]) for i in range(2)]
                if which==0:expected.append(got)
                else:
                    for actual,ref in zip(got,expected[phase]):
                        for name,a,b in zip(errors,actual,ref):
                            errors[name]=max(errors[name],float((a-b).abs().max()))
                            torch.testing.assert_close(a,b,atol=0,rtol=0)
            elapsed=time.perf_counter()-start;timings.append(elapsed)
            log(kind='service_time',target=tag,last=last,actor=actor,optimized=bool(which),seconds=elapsed,solves=pop.observations)
        row=dict(target=tag,last=last,actor=actor,errors=errors,old_seconds=timings[0],new_seconds=timings[1],speedup=timings[0]/timings[1]);checks.append(row);log(kind='passed',**row)
        del populations,pop,agent,expected;gc.collect();torch.cuda.empty_cache()
    names=['pbs_fast_query_population.py','pbs_query_workspaces.py','pbs_gsg_fast_leaf.py']
    result=dict(passed=True,checks=checks,code={name:sha('scripts/'+name) for name in names})
    (OUT/'fast_query_gate.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
