"""Saved S6 averages against historical G50/G100; preserve every scored path."""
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
def check(source,tag,panel):
    from scripts.evaluate_six_frontier import cached_players
    from scripts.six_frontier_references import load_gadget
    from scripts.pbs_match_policies import SPEC
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts.pbs_regularized_gadget import RegularizedPolicy
    d,t,net,players,ident=cached_players(source,tag)
    assert players[0].opening.plan.metrics['updates']==int(tag[3:])
    refs,rid,_=load_gadget(panel,d,t)
    expected=SPEC[panel]
    assert refs[0].search.updates==expected['updates'] and refs[0].search.extra_edges==expected['extra']
    assert rid['recipe']['alpha']==(.5 if panel=='G50' else 1.)
    reports=[]
    for seat,hs in ((0,[0,3,15]),(1,[1,7,31])):
        p=refs[seat];hs=[h for h in hs if p.opening.covers(h)]
        batch=p.tensor_probabilities(hs,seat)
        assert torch.isfinite(batch).all() and (batch>=0).all()
        torch.testing.assert_close(batch.sum(-1),torch.ones_like(batch[...,0]),rtol=2e-5,atol=2e-6)
        for i,h in enumerate(hs):
            torch.testing.assert_close(batch[i],p.opening.rows(h).to(batch),rtol=0,atol=0)
        # An actual late handoff, compared with the original uncached adapter.
        history=sum(1<<c for c in range(58,58+6+seat))
        assert not p.opening.covers(history)
        cls=RegularizedPolicy if panel=='G50' else CommittedPolicy
        original=cls(p.search,seat,p.opening.plan.block(seat),max_blocks=32)
        actual=p.tensor_probabilities([history],seat)
        reference=original.tensor_probabilities([history],seat)
        torch.testing.assert_close(actual,reference,rtol=2e-5,atol=2e-6)
        assert torch.isfinite(actual).all() and (actual>=0).all()
        assert (actual[:,:,1:history.bit_length()+1]==0).all()
        torch.testing.assert_close(actual.sum(-1),torch.ones_like(actual[...,0]),rtol=2e-5,atol=2e-6)
        solves=p.solves
        torch.testing.assert_close(actual,p.tensor_probabilities([history],seat),rtol=0,atol=0)
        assert p.solves==solves
        reports.append(dict(seat=seat,history=history,original_adapter_parity=True,cached_repeat_identical=True))
    atomic(OUT/f'{panel}_validation.json',dict(passed=True,policy=ident,opponent=rid,reports=reports))


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.check:check(a.source,a.tag,a.panels[0]);return
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if a.wait_lock else fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.wait_dir:
            atomic(OUT/'queue.json',dict(stage='waiting_for_duel',panels=a.panels))
            # Wait for the worker's lock, not just the completion marker.
            with (a.wait_dir/'queue.lock').open('a') as prior:
                fcntl.flock(prior,fcntl.LOCK_EX)
                assert json.loads((a.wait_dir/'complete.json').read_text())['stage']=='all_evaluations_complete'
        common=['--source',str(a.source),'--tag',a.tag,'--prefix-tag',a.tag]
        for panel in a.panels:
            if not (OUT/f'{panel}_validation.json').exists():
                run('scripts.queue_six_gadgets',['--source',str(a.source),'--tag',a.tag,'--panels',panel,'--check'],f'{panel}_validation',1800)
            run('scripts.exact_six_frontier',['integrate','--panel',panel,'--seconds','60',*common],f'{panel}_prefix',1800)
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games','32',*common],f'{panel}_32',21600)
        for panel in a.panels:
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games','128',*common],f'{panel}_128',21600)
        done=dict(stage='all_evaluations_complete',tag=a.tag,panels=a.panels,target=128,
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic(OUT/'complete.json',done);atomic(OUT/'queue.json',done)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--tag',required=True)
    p.add_argument('--panels',nargs='+',choices=['G50','G100'],required=True)
    p.add_argument('--wait-dir',type=Path);p.add_argument('--wait-lock',action='store_true')
    p.add_argument('--check',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        failure=dict(stage='failed',error=traceback.format_exc())
        atomic(OUT/'failed.json',failure);atomic(OUT/'queue.json',failure);raise
