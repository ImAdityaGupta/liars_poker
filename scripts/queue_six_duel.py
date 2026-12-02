"""Compare saved4685 against saved2580; no training or opening reconstruction."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import traceback
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.queue_six_frontier_fit import run


@torch.no_grad()
def check(current):
    from scripts.pbs_direct_checkpoint import digest
    from scripts.evaluate_six_frontier import cached_players
    receipt=json.loads((SOURCE/'export_verified.json').read_text())
    assert receipt['passed'] and receipt['metrics']['updates']==2580
    for row in receipt['files']:
        path=SOURCE/row['path']
        assert path.stat().st_size==row['bytes']
        assert digest(path)==row['sha256'],row['path']
    torch.set_num_threads(4)
    d,t,net,ps,ident=cached_players(current,'six4685')
    od,ot,on,other,oid=cached_players(SOURCE,'source2580')
    torch.testing.assert_close(d,od,rtol=0,atol=0)
    torch.testing.assert_close(t,ot,rtol=0,atol=0)
    torch.testing.assert_close(net.experts,on.experts,rtol=0,atol=0)
    assert ident['recipe']==oid['recipe']
    reports=[]
    for update,players in ((4685,ps),(2580,other)):
        assert players[0].opening.plan.metrics['updates']==update
        for seat,hs in ((0,[0,3,15,60]),(1,[1,7,31,112])):
            assert all(h.bit_count()%2==seat for h in hs)
            batch=players[seat].tensor_probabilities(hs,seat)
            assert torch.isfinite(batch).all() and (batch>=0).all()
            torch.testing.assert_close(batch.sum(-1),torch.ones_like(batch[...,0]),rtol=2e-5,atol=2e-6)
            for i,h in enumerate(hs):
                torch.testing.assert_close(batch[i],players[seat].opening.rows(h).to(batch),rtol=0,atol=0)
            reports.append(dict(update=update,seat=seat,rows=len(hs),batch_matches_saved=True))
    # Real handoff adapter checks near the end, with cheap short suffixes.
    for update,players in ((4685,ps),(2580,other)):
        for seat,ply in ((0,8),(1,9)):
            history=sum(1<<c for c in range(55,55+ply))
            assert not players[seat].opening.covers(history)
            a=players[seat].tensor_probabilities([history],seat)
            assert torch.isfinite(a).all() and (a>=0).all()
            torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]),rtol=2e-5,atol=2e-6)
            assert (a[:,:,1:history.bit_length()+1]==0).all()
            solves=players[seat].solves
            torch.testing.assert_close(a,players[seat].tensor_probabilities([history],seat),rtol=0,atol=0)
            assert players[seat].solves==solves
            reports.append(dict(update=update,seat=seat,handoff_history=history,legal=True,cached_repeat_identical=True))
    atomic(OUT/'duel_validation.json',dict(passed=True,source_identity=ident,opponent_identity=oid,reports=reports))


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.check:check(a.source);return
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'duel_validation.json').exists():
            run('scripts.queue_six_duel',['--check','--source',str(a.source)],'validate_duel',3600)
        common=['--source',str(a.source),'--tag','six4685','--prefix-tag','duel','--panel','source2580']
        run('scripts.exact_six_frontier',['integrate','--seconds','60',*common],'duel_exact_prefix',3600)
        for count in (32,128):
            run('scripts.exact_six_frontier',['score','--games',str(count),*common],f'duel_{count}',21600)
        result=dict(stage='all_evaluations_complete',left='six4685',right='source2580',target=128,
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic(OUT/'complete.json',result);atomic(OUT/'queue.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--check',action='store_true')
    a=p.parse_args()
    try:main(a)
    except Exception:
        failure=dict(stage='failed',error=traceback.format_exc())
        atomic(OUT/'failed.json',failure);atomic(OUT/'queue.json',failure);raise
