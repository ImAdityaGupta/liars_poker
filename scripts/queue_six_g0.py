"""Bounded G0 comparisons of the two saved original-matrix six-ply averages."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.queue_six_frontier_fit import run


@torch.no_grad()
def check(source,tag):
    from scripts.evaluate_six_frontier import cached_players
    from scripts.six_frontier_references import load_g0
    d,t,net,players,identity=cached_players(source,tag)
    opening=players[0].opening.plan
    assert opening.metrics['updates']==int(tag[3:])
    reference,rid,_=load_g0(d,t);reports=[]
    for seat in (0,1):
        p=reference[seat];plan=p.opening.plan
        hs=[0,3,15] if seat==0 else [1,7,31]
        hs=[h for h in hs if p.opening.covers(h)]
        batch=p.tensor_probabilities(hs,seat)
        for i,h in enumerate(hs):
            torch.testing.assert_close(batch[i],p.opening.rows(h).to(batch),rtol=0,atol=0)
        frontier=[h for h,n in plan.index.items() if h and int(plan.degrees[n])==0
                  and h.bit_length()<t.shape[-1]-13 and h.bit_count()%2==seat]
        if not frontier:
            frontier=[h|(1<<h.bit_length()) for h,n in plan.index.items() if h and int(plan.degrees[n])==0
                      and h.bit_length()<t.shape[-1]-14 and (h.bit_count()+1)%2==seat]
        history=min(frontier,key=lambda h:(h.bit_length(),h));a=p.tensor_probabilities([history],seat)
        assert torch.isfinite(a).all() and (a>=0).all()
        torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]),rtol=2e-5,atol=2e-6)
        assert (a[:,:,1:history.bit_length()+1]==0).all()
        solves=p.solves;torch.testing.assert_close(a,p.tensor_probabilities([history],seat),rtol=0,atol=0)
        assert p.solves==solves and p.block(history).metrics['gadget_alpha']==0
        reports.append(dict(seat=seat,history=history,legal=True,cached_repeat_identical=True))
    atomic(OUT/'g0_validation.json',dict(passed=True,source=str(source),tag=tag,
        policy=identity,metrics=opening.metrics,opponent=rid,reports=reports))


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.check:check(a.source,a.tag);return
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while a.wait_complete and not a.wait_complete.exists():
            atomic(OUT/'queue.json',dict(stage='waiting_for_current_four_panels',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            time.sleep(15)
        assert (OUT/'assets_verified.json').exists()
        common=['--source',str(a.source),'--tag',a.tag,'--prefix-tag',a.tag]
        if not (OUT/'g0_validation.json').exists():
            run('scripts.queue_six_g0',['--check','--source',str(a.source),'--tag',a.tag],'G0_validation',1800)
        run('scripts.exact_six_frontier',['integrate','--panel','G0','--seconds','60',*common],'G0_prefix',1800)
        for count in (32,128):
            run('scripts.exact_six_frontier',['score','--panel','G0','--games',str(count),*common],f'G0_{count}',21600)
        done=dict(stage='all_evaluations_complete',tag=a.tag,source=str(a.source),opponent='G0',target=128,
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic(OUT/'complete.json',done);atomic(OUT/'queue.json',done)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--tag',required=True)
    p.add_argument('--wait-complete',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        failure=dict(stage='failed',error=traceback.format_exc())
        atomic(OUT/'failed.json',failure);atomic(OUT/'queue.json',failure);raise
