"""CPU-only behavioral audit of saved D1(N006); never build new attacker queries."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import io
import json
from pathlib import Path
import sqlite3
import sys
import time
import zlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55, SPEC
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack
from scripts.pbs_opening_control import prefix_call_value
from liars_poker.env import rules_for_spec

BASE = Path('artifacts/pbs_n006_precision_20261117')
OUT = Path('artifacts/pbs_d1_behavior_20261118')


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def decisions(seat, plies):
    result = {}
    for folder in (BASE, Path('artifacts/pbs_handoff_20261118'),
                   Path('artifacts/pbs_recursive_matches_20261118')):
        path = folder/f'queries_p{seat+1}.sqlite'
        if not path.exists(): continue
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as db:
            for hid, blob in db.execute("SELECT hid,data FROM block_arrays WHERE kind='decision'"):
                history = int(hid, 16)
                if history.bit_count() not in plies: continue
                with np.load(io.BytesIO(zlib.decompress(blob)), allow_pickle=False) as data:
                    choices = data['a000'].copy()
                if history in result: assert np.array_equal(result[history], choices)
                result[history] = choices
    return result


def main():
    began = time.perf_counter(); torch.set_num_threads(2)
    d, t, c = game55('cpu'); tr = Tree(d, t, -1, 0, depth=4, shared_calls=True)
    mean = np.load(BASE/'opening/mean.npy', mmap_mode='r')
    rules = rules_for_spec(SPEC)
    labels = ['CALL']+[rules.render_action(i) for i in range(tr.k)]
    family = ['CALL']+[rules.claims[i][0] for i in range(tr.k)]
    deal = d.double().numpy(); deal /= deal.sum()
    truth = t.numpy().astype(np.float64)
    def dist(weights):
        return [dict(action=i, label=labels[i], mass=float(v)) for i,v in
                sorted(enumerate(weights), key=lambda z:-z[1]) if v>1e-10]
    def grouped(weights):
        return {kind:float(sum(v for i,v in enumerate(weights) if family[i]==kind))
                for kind in dict.fromkeys(family)}
    def moments(ids): return np.asarray(mean[np.asarray(ids)], dtype=np.float64)
    def save(name, value):
        write(name, value)
        print(json.dumps(dict(saved=name, seconds=time.perf_counter()-began)), flush=True)

    # P1 defender: the first D1 response is fully inside the exact opening bank.
    engine = OpeningCallAttack(tr, mean, 0)
    short = engine.solve()
    saved = decisions(0, {1,3})
    first = engine.choices[1].numpy()
    compared = 0
    for ci in range(tr.k):
        if 1<<ci in saved:
            assert np.array_equal(first[ci], saved[1<<ci]), ci
            compared += 1
    open_edges = tr.levels[0]['raises'].numpy()
    op = moments(open_edges)
    opening_mass = np.zeros(tr.k+1); replies = np.zeros_like(opening_mass)
    call_win = call_mass = 0.; per_open = []
    for ci in range(tr.k):
        joint = deal*op[ci,:,None]
        mass = joint.sum(0)
        response = np.bincount(first[ci], weights=mass, minlength=tr.k+1)
        opening_mass[ci+1] = mass.sum(); replies += response
        cw = float((joint[:,first[ci]==0]*truth[:,first[ci]==0,ci]).sum())
        call_win += cw; call_mass += response[0]
        per_open.append(dict(opening=labels[ci+1], mass=float(mass.sum()),
            p2_call_mass=float(response[0]), p1_win_when_p2_calls_mass=cw,
            responses=dist(response)))
    # Exact mass at action 3 and each surviving three-raise public prefix.
    lv = tr.levels[2]; nodes = lv['nodes'].numpy()
    histories = [[j for j in range(tr.k) if tr.masks[int(n)]>>j&1] for n in nodes]
    hs = np.asarray(histories)
    edges = lv['edges'].numpy(); par = tr.parent[edges].numpy()-nodes[0]
    cols = tr.column[edges].numpy()
    own = moments(edges); masses = own@deal
    allowed = first[hs[par,0]] == hs[par,1,None]+1
    reached = (masses*allowed).sum(1)
    third_dist = np.bincount(cols, weights=reached, minlength=tr.k+1)
    calls = cols==0
    call_q = engine.contractions(torch.from_numpy(edges[calls]),
        tr.lasts[tr.parent[torch.from_numpy(edges[calls])]], False).numpy()
    p1_call_win = float((call_q*allowed[calls]).sum())
    terminal3 = float(reached[calls].sum())
    assert abs(call_mass+third_dist.sum()-1) < 2e-6
    # For cached action-4 queries: exact public mass and actual deal composition.
    highest = truth.copy()
    for a in range(tr.k-1): highest[:,:,a] *= 1-truth[:,:,a+1:].max(2)
    totals = dict(known_mass=0., p2_call_mass=0., p1_win_p2_call_mass=0.,
        p2_raise_mass=0., p2_raise_true_mass=0., p2_raise_unbeatable_mass=0.)
    fourth_dist = np.zeros(tr.k+1); examples=[]; by_open={}
    for idx in np.where((cols>0)&(reached>1e-12))[0]:
        cc,rr = hs[par[idx]]; aa=int(cols[idx])-1
        hid=(1<<int(cc))|(1<<int(rr))|(1<<aa)
        if hid not in saved:continue
        choice=saved[hid]; assert np.all((choice==0)|(choice>aa+1))
        joint=deal*own[idx,:,None]*allowed[idx,None,:]
        mass=joint.sum(0); prob=float(mass.sum())
        fourth_dist += np.bincount(choice, weights=mass, minlength=tr.k+1)
        zero=choice==0; rz=~zero
        win=float((joint[:,zero]*truth[:,zero,aa]).sum())
        true=float((joint[:,rz]*truth[:,np.where(rz)[0],choice[rz]-1]).sum())
        unbeatable=float((joint[:,rz]*highest[:,np.where(rz)[0],choice[rz]-1]).sum())
        vals=dict(known_mass=prob,p2_call_mass=float(mass[zero].sum()),
            p1_win_p2_call_mass=win,p2_raise_mass=float(mass[rz].sum()),
            p2_raise_true_mass=true,p2_raise_unbeatable_mass=unbeatable)
        for key,val in vals.items():totals[key]+=val
        bucket=by_open.setdefault(labels[cc+1],{key:0. for key in vals})
        for key,val in vals.items():bucket[key]+=val
        examples.append(dict(history=[labels[cc+1],labels[rr+1],labels[aa+1]],
            **vals,responses=dist(np.bincount(choice,weights=mass,minlength=tr.k+1))))
    survival=float(reached[(cols>0)&(cols<tr.k)].sum())
    save('p1.json', dict(exact_restricted_score=short['defender_win_percent'],
        first_cached_choices_verified=compared,opening_distribution=dist(opening_mass),
        opening_families=grouped(opening_mass),p2_first_distribution=dist(replies),
        p2_first_families=grouped(replies),p2_first_call_mass=call_mass,
        p1_win_p2_first_call_mass=call_win,p1_second_distribution=dist(third_dist),
        p1_second_families=grouped(third_dist),p1_second_call_mass=terminal3,
        p1_win_p1_second_call_mass=p1_call_win,survival_three_raises=survival,
        per_opening=per_open, cached_fourth=totals,cached_fourth_by_opening=by_open,
        p2_second_distribution=dist(fourth_dist),p2_second_families=grouped(fourth_dist),
        examples=sorted(examples,key=lambda z:-z['known_mass'])[:15],
        coverage_note='Action-4 totals cover only cached histories; no extrapolation to uncached prefixes.'))

    # P2 defender: actual cached D1 opening, followed by D1's exact next reply.
    del engine, own, masses
    p2saved=decisions(1,{0,2})
    e2=OpeningCallAttack(tr,mean,1)
    e2.solve(one_decision=True)
    opening=e2.choices[0][0].numpy().copy()
    if 0 in p2saved:assert np.array_equal(opening,p2saved[0])
    result=e2.solve(fixed={0:opening})
    match=total=0
    for row,node in enumerate(tr.levels[2]['nodes'].tolist()):
        hid=int(tr.masks[node])
        if hid in p2saved:
            total+=1;match+=np.array_equal(e2.choices[2][row].numpy(),p2saved[hid])
    openmass=np.bincount(opening,weights=deal.sum(1),minlength=tr.k+1)
    reply=np.zeros(tr.k+1); call_win=0.
    for ci in range(tr.k):
        ids=np.arange(int(tr.offsets[ci+1]),int(tr.offsets[ci+1]+tr.degrees[ci+1]))
        # P2's first action moments have no prior own decision.
        p=moments(ids); marginal=(deal*(opening==ci+1)[:,None]).sum(0)
        reply[tr.column[ids].numpy()] += p@marginal
        call_win += float(((deal*(opening==ci+1)[:,None])*(1-truth[:,:,ci])*p[0,None,:]).sum())
    save('p2.json',dict(d1_openings=dist(openmass),d1_opening_families=grouped(openmass),
        defender_first_distribution=dist(reply),defender_first_families=grouped(reply),
        defender_first_call_mass=float(reply[0]),defender_win_first_call_mass=call_win,
        fixed_d1_early_then_call_score=result['defender_win_percent'],
        third_decision_cached_checked=total,third_decision_cached_equal=match,
        survival_three_raises=e2.surviving_prefix_mass(),
        opening_by_hand=[dict(hand=c[i].int().tolist(),action=labels[a],mass=float(deal.sum(1)[i])) for i,a in enumerate(opening)]))

    # Existing matched scores: use all common completed games, no new play.
    folder=Path('artifacts/pbs_recursive_matches_20261118/records')
    samples=[]
    for seat in (0,1):
        for path in sorted(folder.glob(f'N006_confirmation_p{seat+1}_*.json')):
            rec=json.loads(path.read_text()); game=rec['game']
            pref=torch.load(BASE/'prefixes'/f'confirmation_p{seat+1}_{game:05d}.pt',map_location='cpu',weights_only=False)
            extra={}
            z=prefix_call_value(pref,t,seat)
            mu=(short['defender_win_percent'] if seat==0 else result['defender_win_percent'])/100
            extra['exact_opening_controlled']=mu+rec['score']-z+rec['controls'][-1]-pref['controls'][-1]
            extra['forced_call_score']=z
            if not pref['done']:
                hid=int(pref['history']); last=hid.bit_length()-1
                joint=pref['joint'][0].double().numpy()
                cols=np.arange(last+1,tr.k+1);cols[0]=0
                if seat==0:
                    assert hid in saved
                    policy=(cols[:,None]==saved[hid][None]).astype(float)
                else:
                    policy=pref['policy'].double().numpy()
                policy/=policy.sum(0,keepdims=True)
                probs=policy@joint.sum(0);probs/=probs.sum()
                rng=np.random.default_rng();rng.bit_generator.state=pref['rng']
                chosen=min(int(np.searchsorted(probs.cumsum(),rng.random())),len(cols)-1)
                action=int(cols[chosen])
                updated=joint*policy[chosen,None];updated/=updated.sum()
                extra.update(fourth_action=labels[action],fourth_call=action==0,
                    prefix_claims=[labels[i+1] for i in range(tr.k) if hid>>i&1],
                    p1_win_if_p2_calls_at_fourth=float((joint*truth[:,:,last]).sum()))
                if action==0:
                    terminal=truth[:,:,last] if seat==0 else 1-truth[:,:,last]
                    diff=abs(float((updated*terminal).sum())-rec['score'])
                    # Production normalizes float32 policy rows before double scoring.
                    assert diff<1e-6, (seat,game,diff,rec['score'])
                    extra['terminal_replay_abs_error']=diff
                if action>0:
                    x=pref['x'][0].double().numpy();y=pref['y'][0].double().numpy()
                    y=y*pref['belief'][chosen].double().numpy();y/=y.sum()
                    stored=Path('artifacts/pbs_recursive_matches_20261118/positions')/f'CG246_confirmation_p{seat+1}_{game:05d}.pt'
                    if stored.exists():
                        positions=torch.load(stored,map_location='cpu',weights_only=False)
                        if positions:
                            first=positions[0]
                            assert int(first['history']) == hid|(1<<(action-1))
                            np.testing.assert_allclose(x,first['x'][0].numpy(),atol=1e-6,rtol=1e-4)
                            np.testing.assert_allclose(y,first['y'][0].numpy(),atol=1e-6,rtol=1e-4)
                            extra['stored_handoff_verified']=True
                    actual=updated if seat==0 else updated.T
                    pred=deal*(y[None] if seat==0 else x[:,None])
                    if seat==1:pred=pred.T
                    pred/=np.maximum(pred.sum(1,keepdims=True),1e-300)
                    ownmass=actual.sum(1)
                    actual=actual/np.maximum(ownmass[:,None],1e-300)
                    tv=(np.abs(actual-pred).sum(1)/2*ownmass).sum()
                    extra['opponent_posterior_tv_after_fourth']=float(tv)
                    claim_truth=truth[:,:,action-1] if seat==0 else truth[:,:,action-1].T
                    actual_call=(actual*(1-claim_truth)).sum(1)
                    assumed_call=(pred*(1-claim_truth)).sum(1)
                    extra['call_win_actual']=float(actual_call@ownmass)
                    extra['call_win_assumed']=float(assumed_call@ownmass)
                    extra['call_value_abs_error']=float(np.abs(actual_call-assumed_call)@ownmass)
                    # Search's mass guarantee is under its PBS, not the actual D1 posterior.
                    model_joint=deal*x[:,None]*y[None];model_joint/=model_joint.sum()
                    kept=[]
                    for marg in (model_joint.sum(1),model_joint.sum(0)):
                        order=np.argsort(marg,kind='stable');keep=np.ones(tr.h,dtype=bool)
                        keep[order[np.cumsum(marg[order])<=5e-5]]=False;kept.append(keep)
                    keep_joint=kept[0][:,None]&kept[1][None]
                    extra['compression_model_omitted']=float(model_joint[~keep_joint].sum())
                    extra['compression_actual_omitted']=float(updated[~keep_joint].sum())
            samples.append(dict(seat=seat,game=game,prefix_done=pref['done'],
                history=str(pref.get('history',0)),plies=rec['plies'],score=rec['score'],
                corrected=rec['score']+rec['controls'][-1],
                reached_suffix=rec.get('new_solves',0)>0,**extra))
    save('samples.json',samples)
    save('status.json',dict(kind='complete',seconds=time.perf_counter()-began))


if __name__=='__main__':main()
