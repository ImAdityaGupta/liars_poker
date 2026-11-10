"""Two inexpensive attribution checks for the finite hybrid-initialisation pilot."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json, math, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs_two_action import TwoActionSearch, hybrid_proposal
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


class ProposalOnlySearch(TwoActionSearch):
    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        p=hybrid_proposal(self.tree(last,actor),self.histories,self.opponent)
        return dict(sampled_policy=p,values=(torch.zeros_like(x),torch.zeros_like(y)),
                    trace=p.expand(updates,-1,-1) if trace else None)


def main():
    import fcntl
    out=Path('artifacts/pbs55_two_action_20261107'); source=Path('artifacts/pbs55_20261105/main')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX); assert (source/'PAUSE').exists()
        summary=json.loads((out/'summary.json').read_text())
        def log(**kw):
            event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            print(json.dumps(event),flush=True)
            atomic_json(out/'status.json',event);atomic_json(out/'summary.json',summary)
            atomic_json(source/'two_action_experiment.json',dict(status=event,summary=summary))
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');net=SharedCompactValue(d,t,c).to(d.device).eval()
        net.load_state_dict(torch.load('artifacts/pbs55_speed_20261107/compact616.pt',map_location='cpu',weights_only=True)['model'])
        checkpoint=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
        coeff=checkpoint['calibration']['coefficients'];del checkpoint
        opponent=Opponent55();games=summary['config']['games'];seed=summary['config']['seed']+7000001
        for name in ('cold128','hybrid_only'):
            if any(r['variant']==name for r in summary['evaluations']):continue
            search=(TwoActionSearch(d,t,net) if name=='cold128' else ProposalOnlySearch(d,t,net,opponent=opponent))
            updates=128 if name=='cold128' else 512
            log(kind='attribution_match_start',variant=name)
            result=evaluate_claim_order(search,opponent,games,lambda **kw:log(variant=name,**kw),
                updates=updates,seed=seed,coefficients=coeff)
            atomic_json(out/(name+'_evaluation.json'),result)
            summary['evaluations'].append(dict(variant=name,updates=updates if name=='cold128' else 0,
                seconds=result['seconds'],search_queries=result['search_queries'],seats=result['seats']))
            search.clear();log(kind='attribution_match_complete',variant=name)
        for name,refname in [('hybrid15_128','cold128'),('hybrid_only','cold512')]:
            if any(r['variant']==name and r.get('reference')==refname for r in summary['paired']):continue
            candidate=json.loads((out/(name+'_evaluation.json')).read_text())
            baseline=json.loads((out/(refname+'_evaluation.json')).read_text());pairs=[]
            for seat in (0,1):
                def scores(z):return np.asarray(z['scores'][seat])+np.asarray(z['controls'][seat])@np.asarray(coeff[seat])
                delta=scores(candidate)-scores(baseline);mean=100*float(delta.mean())
                radius=196*float(delta.std(ddof=1))/math.sqrt(len(delta))
                pairs.append(dict(seat=seat,delta_pp=mean,ci95=[mean-radius,mean+radius]))
            summary['paired'].append(dict(variant=name,reference=refname,seats=pairs))
        log(kind='all_finite_two_action_checks_complete_main_training_paused')


if __name__=='__main__':main()
