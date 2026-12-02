"""Exact per-hand opening action values up to the frozen-policy frontier.

Force each opening action for ALL possible P1 hands, then follow the same frozen
response and continuation rows. Integrate CALL outcomes exactly. Keep unknown
tail mass as rigorous [0,1] continuation bounds; also show a clearly-labelled
immediate-CALL-at-frontier proxy. No CFR solves, best response or sampling.
"""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'opening_actions_20261129'


@torch.no_grad()
def integrate(rows, d, truth, actions, batch=128, max_ply=None, log=None):
    """Return conditional values for every P1 hand, never condition on root play.

    d[i,j] is physical-deal joint weight. x/y are unnormalised realization
    factors after the forced opening. root pi(i,a) is deliberately absent.
    """
    d, truth = d.double(), truth.double()
    h, k = len(d), truth.shape[-1]
    denom = d.sum(1)
    assert bool((denom > 0).all())
    terminal = d.new_zeros(len(actions), h)
    completed = torch.zeros_like(terminal)
    tail = torch.zeros_like(terminal)
    proxy_tail = torch.zeros_like(terminal)
    pending = [(list(1 << (a-1) for a in actions), torch.arange(len(actions), device=d.device),
                d.new_ones(len(actions), h), d.new_ones(len(actions), h))]
    nodes = frontiers = 0
    began = time.perf_counter()
    while pending:
        # Consolidate across parent batches before regrouping by latest claim.
        # Otherwise thousands of tiny sibling batches defeat GPU batching.
        if len(pending) > 1:
            hs = [hist for item in pending for hist in item[0]]
            merged = (hs, *(torch.cat([item[i] for item in pending]) for i in (1,2,3)))
            pending = [merged]
        nxt = []
        for hs, tags, xx, yy in pending:
            groups = defaultdict(list)
            for i, hist in enumerate(hs):
                groups[(hist.bit_count(), hist.bit_length())].append(i)
            for (ply, length), ids in groups.items():
                actor = ply % 2
                for begin in range(0, len(ids), batch):
                    ii = ids[begin:begin+batch]
                    histories = [hs[i] for i in ii]
                    x, y, tag = xx[ii], yy[ii], tags[ii]
                    # Last legal claim has a forced CALL even if not exported.
                    missing = [j for j,hist in enumerate(histories)
                               if length < k and (not rows[actor].covers(hist)
                                   or max_ply is not None and ply >= max_ply)]
                    if missing:
                        xm, ym, tm = x[missing], y[missing], tag[missing]
                        mass = xm * (ym @ d.T)
                        wins = truth[:,:,length-1] if actor == 1 else 1-truth[:,:,length-1]
                        value = xm * (ym @ (d*wins).T)
                        tail.index_add_(0, tm, mass)
                        proxy_tail.index_add_(0, tm, value)
                        frontiers += len(missing)
                    missing_set = set(missing)
                    active = [j for j in range(len(ii)) if j not in missing_set]
                    if not active: continue
                    x, y, tag = x[active], y[active], tag[active]
                    histories = [histories[j] for j in active]
                    p = rows[actor].rows(histories).double()
                    # Make exported float32 probability roundoff explicit.
                    z = p.sum(-1, keepdim=True)
                    assert bool((z > 0).all()) and bool(torch.isfinite(p).all())
                    p /= z
                    cp = p[:,:,0]
                    cx, cy = (x*cp, y) if actor == 0 else (x, y*cp)
                    wins = truth[:,:,length-1] if actor == 1 else 1-truth[:,:,length-1]
                    terminal.index_add_(0, tag, cx * (cy @ (d*wins).T))
                    completed.index_add_(0, tag, cx * (cy @ d.T))
                    # No mass cutoff: omit only identically zero branches.
                    own = x if actor == 0 else y
                    support = ((p[:,:,1:] > 0) & (own[:,:,None] > 0)).any(1)
                    bi, ai = torch.where(support)
                    if len(bi):
                        aa = ai+1
                        like = p[bi,:,aa]
                        nx, ny = (x[bi]*like,y[bi]) if actor == 0 else (x[bi],y[bi]*like)
                        nh = [histories[b] | (1 << int(a)) for b,a in zip(bi.tolist(),ai.tolist())]
                        nxt.append((nh,tag[bi],nx,ny))
                    nodes += len(histories)
        pending = nxt
        if log: log(dict(ply=ply, nodes=nodes, frontiers=frontiers,
                         pending=sum(len(z[0]) for z in pending), seconds=time.perf_counter()-began))
    mass_error = float(((completed+tail)/denom-1).abs().max())
    assert mass_error < 2e-8, mass_error
    return dict(actions=actions, lower=(terminal/denom).cpu().tolist(),
                upper=((terminal+tail)/denom).cpu().tolist(),
                call_proxy=((terminal+proxy_tail)/denom).cpu().tolist(),
                tail=(tail/denom).cpu().tolist(), nodes=nodes, frontiers=frontiers,
                mass_error=mass_error, seconds=time.perf_counter()-began)


def main(a):
    from scripts.run_pbs_opening_precision import load_rows_only
    from scripts.pbs_exact_opening import FrozenOpeningRows
    from scripts.run_pbs_five_search import setup
    from scripts.review_pbs_final_openings import SPEC, root_rows
    from liars_poker.core import possible_starting_hands
    from liars_poker.env import rules_for_spec
    from scripts.pbs_continuation_study import atomic
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    d,t,_,_ = setup()
    paths = {'G50':LAB/'matrix_refit_20261125/refit/opening_4096',
             '2x2_50':LAB/'continuation_games_20261126/final/opening'}
    # Common G50 P2 response; two P1 continuation policies.
    opp_plan = load_rows_only(paths['G50'])
    opp = FrozenOpeningRows(opp_plan,1,d.device)
    for own in a.policies:
        dest = OUT/f'{own}_vs_G50.json'
        if dest.exists() and not a.force:
            print(f'Reusing {dest}',flush=True);continue
        plan = opp_plan if own == 'G50' else load_rows_only(paths[own])
        provider = FrozenOpeningRows(plan,0,d.device)
        def log(v):
            atomic(OUT/'status.json',dict(stage='integrating',policy=own,**v))
            print(json.dumps(dict(policy=own,**v)),flush=True)
        result = integrate([provider,opp],d,t,a.actions,a.batch,max_ply=a.max_ply,log=log)
        p,_ = root_rows(paths[own])
        w = (d.double().sum(1)/d.double().sum()).cpu().numpy()
        claims = rules_for_spec(SPEC).claims
        result.update(policy=own,opponent='G50',hands=[list(h) for h in possible_starting_hands(SPEC)],
                      weights=w.tolist(),root_policy=p.tolist(),
                      labels=[str(claims[c-1]) for c in a.actions],max_ply=a.max_ply,
                      method='Exact counterfactual frozen-prefix CALL integration; per-hand physical deals; unknown suffix bounds',
                      utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        result['summary'] = [dict(action=act,label=result['labels'][i],
            lower_percent=float(100*np.dot(w,result['lower'][i])),
            upper_percent=float(100*np.dot(w,result['upper'][i])),
            call_proxy_percent=float(100*np.dot(w,result['call_proxy'][i])),
            tail_percent=float(100*np.dot(w,result['tail'][i]))) for i,act in enumerate(a.actions)]
        atomic(dest,result)
        print(json.dumps(dict(policy=own,summary=result['summary'],seconds=result['seconds'])),flush=True)
        del provider
        if own != 'G50': del plan
        gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'status.json',dict(stage='complete'))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--policies',nargs='+',default=['G50','2x2_50'])
    p.add_argument('--actions',type=int,nargs='+',default=list(range(1,13)))
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--max-ply',type=int)
    p.add_argument('--force',action='store_true')
    main(p.parse_args())
