"""Compare old/new allocation paths without changing CFR arithmetic or trees."""
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts import pbs_sog as sog
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_mixed_roots import MixedRootChoiceSearch
from scripts.run_pbs_sog import history_for,atomic
from scripts.run_pbs_sog_recipe_study import event,STUDY,LAB


def previous_normalize(self):
    mass=self.choice_reg.sum(1,keepdim=True)
    self.choice_p.copy_(torch.where(mass>0,self.choice_reg/mass.clamp_min(1e-30),.5))


@torch.no_grad()
def main():
    event(stage='memory_gate_start',candidate='memory_parity',pid=os.getpid())
    d,t,c=setup();state=torch.load(LAB/'matrix_cycles_repeat/checkpoint.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    rows=torch.load(LAB/'matrix_cycles_repeat/queries_16.pt',map_location='cpu',weights_only=False)
    update=ExplicitChoiceEngine.update_choice_policy;retain=sog.retain_growth_state;results=[]
    try:
        for actor in (0,1):
            bb=[r for r in rows if r['actor']==actor and 8<=r['last']<16][:8];assert len(bb)==8
            x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
            reference=None;timing=[]
            for legacy in (True,False):
                ExplicitChoiceEngine.update_choice_policy=previous_normalize if legacy else update
                sog.retain_growth_state=(lambda e:e) if legacy else retain
                gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
                q=MixedRootChoiceSearch(d,t,net,actual_lasts=[r['last'] for r in bb],updates=128,
                    extra_edges=16384).solve(history_for(min(r['last'] for r in bb),actor),x,y)
                tensors=[p.cpu() for p in q.p]+[v[:,0].cpu() for v in q.values+q.br]
                if reference is None:reference=tensors;index=q.index
                else:
                    assert q.index==index
                    for a,b in zip(reference,tensors):torch.testing.assert_close(a,b,rtol=0,atol=0)
                record=dict(actor=actor,legacy=legacy,seconds=time.perf_counter()-begin,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,edges=q.metrics['edges'])
                timing.append(record);event(stage='memory_gate',candidate='memory_parity',**record)
                del q,tensors;gc.collect();torch.cuda.empty_cache()
            results.append(dict(actor=actor,bit_exact=True,measurements=timing))
    finally:
        ExplicitChoiceEngine.update_choice_policy=update;sog.retain_growth_state=retain
    atomic(STUDY/'memory_gate.json',results);event(stage='memory_gate_complete',candidate='memory_parity',results=results)


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        event(stage='failed',candidate='memory_parity',error=traceback.format_exc());raise
