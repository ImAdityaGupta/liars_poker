"""Measure reply-normalization/tie changes on real frozen defender queries."""
import gc,json,os,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_sog_evaluation import ActualD1
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_explicit_choice import ExplicitChoiceSearch
from scripts.pbs_sog import SOGPolicy
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'d1_numerical_status.json',v)
    with (OUT/'d1_numerical_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


@torch.no_grad()
def main():
    d,t,c=setup();hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    search=ExplicitChoiceSearch(d,t,net,updates=512);one=d.new_full((1,len(d)),1/len(d));opening=None
    for name in ('hybrid152','explicit_choice'):
        if name=='explicit_choice':
            log(stage='opening');opening=search.solve(0,one,one,updates=4096)
        for seat in (0,1):
            target=(SimpleNamespace(seat=seat,search=SimpleNamespace(d=d,t=t),tensor_probabilities=hybrid.tensor_probabilities)
                    if name=='hybrid152' else SOGPolicy(search,seat,opening,max_blocks=128))
            raw=ActualD1(target);stable=StableActualD1(target)
            histories=([1,1<<6,1<<18,1<<35] if seat==0 else [0,1|(1<<6),(1<<6)|(1<<18),(1<<18)|(1<<35)])
            for h in histories:
                start=time.perf_counter();a=raw.attack.choices([h])[0];b=stable.attack.choices([h])[0]
                qr=raw.attack.q[h];qs=stable.attack.q[h];finite=np.isfinite(qr)&np.isfinite(qs)
                p=raw.attack.population.probs
                norms=[np.max(np.abs(z.sum(1)-1)) for hid,z in p.items() if hid.bit_count()%2==seat]
                good_call=(qs[:,0]>=1-1e-12)&(b==0)&(a!=0)
                prior=d.double().sum(1).cpu().numpy();prior/=prior.sum()
                log(stage='comparison',model=name,defender=seat,history=str(h),last=h.bit_length()-1,
                    changed_hands=int((a!=b).sum()),hands=len(a),prior_mass_changed=float(prior[a!=b].sum()),
                    certain_call_skipped=int(good_call.sum()),raw_over_one=float(np.maximum(qr-1,0).max()),
                    max_value_change=float(np.abs(qr[finite]-qs[finite]).max()),max_row_normalization_error=float(max(norms,default=0)),
                    stable_value_loss_from_old_action=float((qs.max(1)-qs[np.arange(len(a)),a]).max()),seconds=time.perf_counter()-start)
            del raw,stable,target;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')


if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
