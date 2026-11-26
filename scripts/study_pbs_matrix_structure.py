"""Matched CALL/M mechanism tests. Frozen model, normalized actual-policy D1.

This isolated study never changes production weights or the paused learner.
Saved openings and indexed score streams support interruption and extension.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'matrix_structure_20261123'
SOURCE = 'matrix_fit_review_20261122/projected_payoff.pt'


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def event(**row):
    row['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    atomic(OUT/'status.json', row)
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def components(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_learning_lab import model
    from scripts.pbs_sog_matrix_value import MatrixSearch, ChoiceMatrixSearch
    from scripts.pbs_sog_explicit_choice import GreedyAverageChoiceSearch
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
    if a.name in ('mandatory_refit','mandatory_refit_long') and a.source==SOURCE:
        a.source=f'matrix_structure_20261123/{a.name}.pt'
    d,t,c = setup()
    state = torch.load(LAB/a.source, map_location='cpu', weights_only=False)
    net = model(d,t,c,'matrix_choice',state=state['model']).requires_grad_(False)
    with torch.no_grad():
        if a.payoff == 'call':
            net.correction.zero_()
        elif a.payoff == 'zero':
            net.correction.copy_(-net.call_utility)
        elif a.payoff == 'prior_choice':
            u=(net.call_utility+net.correction).clamp(-1,1)
            choose=(u*d[None]).sum(-1)>=(net.call_utility*d[None]).sum(-1)
            # Freeze a hand-dependent CALL/M decision at the chance prior.
            # No hidden opponent hand enters the decision.
            net.correction.copy_(torch.where(choose[:,:,None],u,net.call_utility)-net.call_utility)
        elif a.payoff.startswith('rank'):
            rank = int(a.payoff[4:])
            u = (net.call_utility+net.correction).clamp(-1,1)
            left,s,right = torch.linalg.svd(u, full_matrices=False)
            approx = ((left[:,:,:rank]*s[:,None,:rank])@right[:,:rank]).clamp(-1,1)
            net.correction.copy_(approx-net.call_utility)
        net.prepare()
    classes = dict(explicit=FastExplicitChoiceSearch, mandatory=MatrixSearch,
                   greedy_requery=ChoiceMatrixSearch, greedy_average=GreedyAverageChoiceSearch)
    search = classes[a.rule](d,t,net,updates=a.later,extra_edges=a.extra,
        progress=lambda v:event(stage='search',candidate=a.name,**v))
    return d,t,c,net,search


def settings(a, net):
    return dict(source=a.source, rule=a.rule, payoff=a.payoff,
                digest=hashlib.sha256(net.call_payoff.cpu().numpy().tobytes()).hexdigest(),
                opening_updates=a.opening, later_updates=a.later, extra_edges=a.extra,
                selection_updates=16, passes=2, terminal_cutoff=10,
                seed=a.seed, d1='normalized_actual_policy', control_rollouts=256)


def candidate(a):
    import torch
    from scripts.pbs_sog import SOGPolicy
    from scripts.pbs_sog_opening_cache import OpeningBlock
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.pbs55_runtime import Opponent55
    from scripts.run_pbs_sog import stats, save
    import numpy as np
    d,t,c,net,search = components(a)
    out = OUT/a.name
    out.mkdir(exist_ok=True)
    config = settings(a,net)
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text()) == config
    else:
        atomic(out/'config.json',config)
    start=time.perf_counter()
    with torch.no_grad():
        if not (out/'opening.pt').exists():
            x=d.new_full((1,len(d)),1/len(d))
            q=search.solve(0,x,x,updates=a.opening)
            blocks=[OpeningBlock(q,s) for s in (0,1)]
            p=q.rows(0)[0]
            probabilities=(p*(d.sum(1)/d.sum())[:,None]).sum(0).cpu().tolist()
            atomic(out/'opening_summary.json',dict(metrics=q.metrics,action_probabilities=probabilities))
            save(out/'opening.pt',blocks)
            event(stage='opening_saved',candidate=a.name,**q.metrics)
            del q,p
            gc.collect();torch.cuda.empty_cache()
        else:
            blocks=torch.load(out/'opening.pt',map_location='cpu',weights_only=False)
            event(stage='opening_reused',candidate=a.name)
        if a.mode=='opening':return
        hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
        scores={}
        for seat in (0,1):
            defender=SOGPolicy(search,seat,blocks[seat],max_blocks=256)
            attack=StableActualD1(defender)
            players=[attack,attack];players[seat]=defender
            controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed+seat,inference_rows=16384)
            saved=[r for r in records(out/'matches.jsonl') if r['seat']==seat]
            assert [r['index'] for r in saved] == list(range(len(saved)))
            assert all(r['seed']==a.seed for r in saved)
            values=[r['controlled'] for r in saved]
            for i in range(len(saved),a.games):
                solves,seconds=defender.solves,defender.seconds
                tic=time.perf_counter()
                rng=np.random.default_rng(a.seed+seat*10000+i+50000000)
                controls.generator.manual_seed(a.seed+seat*10000+i+70000000)
                record=play(d,t,players,rng,control=controls,tracked=seat)
                values.append(record['controlled'])
                record.update(seat=seat,index=i,seed=a.seed,seconds=time.perf_counter()-tic,
                    new_solves=defender.solves-solves,resolver_seconds=defender.seconds-seconds)
                with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                event(stage='evaluation',candidate=a.name,seat=seat,completed=i+1,requested=a.games,
                      score=stats(values),seconds=time.perf_counter()-start)
            scores[f'P{seat+1}']=stats(values)
            del defender,attack,players,controls
            gc.collect();torch.cuda.empty_cache()
        gap=100-sum(s['win_percent'] for s in scores.values())
        half=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in scores.values()])
        result=dict(scores=scores,gap=gap,gap_ci=[gap-half,gap+half],config=config,
                    seconds=time.perf_counter()-start,opening_metrics=blocks[0].metrics)
        atomic(out/'result.json',result)
        event(stage='score_complete',candidate=a.name,**result)


def gates(a):
    import torch
    from scripts.pbs_gsg_search import GSGTree
    from scripts.pbs_sog_matrix_value import MatrixEngine,ChoiceMatrixValue,ChoiceMatrixEngine
    from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine,GreedyAverageChoiceEngine
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
    from scripts.pbs_sog_call_search import DirectCallEngine
    from tests.test_pbs_sog import toy
    output=[]
    with torch.no_grad():
        d,t,x,y=toy('cuda')
        for actor in (0,1):
            for protected in (None,actor):
                tr=GSGTree(3,-1,actor,'cuda',2)
                net=ChoiceMatrixValue(d,t);net.prepare()
                reference=None
                for cls in (DirectCallEngine,MatrixEngine,ChoiceMatrixEngine,
                            GreedyAverageChoiceEngine,FastExplicitChoiceEngine):
                    e=cls(tr,d,t,net=net,graph=True,protected=protected)
                    e.compile(x,y,None if protected is None else x.new_full(x.shape,.15))
                    e.advance(256)
                    p,reach,v,br=e.inspect()
                    got=[z.clone() for z in (*p,*v,*br)]
                    if reference is None:reference=got
                    else:
                        for u,w in zip(got,reference):torch.testing.assert_close(u,w,rtol=1e-7,atol=1e-9)
                    e.close();del e;gc.collect();torch.cuda.empty_cache()
                output.append(dict(actor=actor,protected=protected,duplicate_call_parity=True))
        # The learned M itself is unchanged by search-rule selection.
        d,t,c,net,search=components(a)
        x=d.new_full((1,len(d)),1/len(d))
        tr=GSGTree(t.shape[-1],-1,0,'cuda',2)
        for cls in (MatrixEngine,ChoiceMatrixEngine,GreedyAverageChoiceEngine,FastExplicitChoiceEngine):
            e=cls(tr,d,t,net=net,graph=True);e.compile(x,x)
            for count in (128,384,1536):
                e.advance(count);p,reach,v,br=e.inspect()
                joint=((x@d)*x).sum()
                zero=float(((v[0][:,0]*x).sum()+(v[1][:,0]*x).sum())/joint)
                gap=float(sum((br[s][:,0]*x).sum() for s in (0,1))/joint)
                assert abs(zero)<2e-5,(cls.__name__,zero)
                assert all(torch.isfinite(z).all() for z in (*p,*v,*br))
                row=dict(engine=cls.__name__,updates=int(e.counter),zero_sum_error=zero,restricted_gap=gap)
                output.append(row);event(stage='fixed_tree_probe',**row)
            e.close();del e;gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'gates.json',dict(complete=True,results=output))
    event(stage='gates_passed',cases=len(output))


def data_audit(a):
    """Saved-data capacity/coverage screen; no labels or policy training."""
    import collections
    import torch
    from scripts.pbs_sog_learning_lab import FitData, model
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    d,t,c,net,search=components(a)
    replay={r['key']:r for r in torch.load(LAB/'matrix_cycles_repeat/checkpoint.pt',map_location='cpu',weights_only=False)['replay']}
    for cycle in range(17,21):
        replay.update({r['key']:r for r in torch.load(LAB/f'matrix_cycles_richer_20261122/labels_{cycle:02d}.pt',map_location='cpu',weights_only=False)})
    rows=list(replay.values())
    assert len(rows)==47201,'Freeze the same cycle21 replay; do not silently use newer data'
    data=FitData(model(d,t,c,'small'),rows,build_features=False)
    original=(net.call_utility+net.correction).clamp(-1,1).clone()
    variants={};coverage=[];start=time.perf_counter()
    with torch.no_grad():
        left,s,right=torch.linalg.svd(original,full_matrices=False)
        for name in ('learned','call','zero','rank1','rank4','rank16','rank64'):
            if name=='learned':u=original
            elif name=='call':u=net.call_utility
            elif name=='zero':u=torch.zeros_like(original)
            else:
                rank=int(name[4:]);u=((left[:,:,:rank]*s[:,None,:rank])@right[:,:rank]).clamp(-1,1)
            net.correction.copy_(u-net.call_utility);net.prepare()
            result={}
            for split,ids in (('train',data.train),('heldout',data.valid)):
                sums=dict(posterior=0.,uniform=0.,actor_continue=0.,actor_strict_continue=0.,plain_actor_error=0.,actor_call_error=0.,
                          choice_actor_error=0.,active_error=0.,inactive_error=0.,active_mass=0.,inactive_mass=0.)
                for ix in ids.split(128):
                    x,y,last,actor=data.x[ix],data.y[ix],data.last[ix],data.actor[ix]
                    pred=net.predict(last,x,y,actor)
                    err=(pred-data.target[ix]).square()
                    sums['posterior']+=float((err*data.posterior[ix]).sum())
                    sums['uniform']+=float(err.mean(1).sum())
                    own=torch.where(actor[:,None]==0,x,y);opp=torch.where(actor[:,None]==0,y,x)
                    wp=torch.where(actor[:,None]==0,data.posterior[ix,:len(d)],data.posterior[ix,len(d):])*2
                    mass=(opp@d.T).clamp_min(1e-30)
                    vm=torch.bmm(net.call_payoff[last],opp[:,:,None]).squeeze(-1)/mass
                    vc=torch.bmm((net.call_utility*d[None])[last],opp[:,:,None]).squeeze(-1)/mass
                    target=torch.where(actor[:,None]==0,data.target[ix,:len(d)],data.target[ix,len(d):])
                    predicted_actor=torch.where(actor[:,None]==0,pred[:,:len(d)],pred[:,len(d):])
                    active=(vm>=vc)
                    sums['actor_continue']+=float(((vm>=vc)*wp).sum())
                    sums['actor_strict_continue']+=float(((vm>vc+1e-5)*wp).sum())
                    sums['plain_actor_error']+=float(((vm-target).square()*wp).sum())
                    sums['actor_call_error']+=float(((vc-target).square()*wp).sum())
                    sums['choice_actor_error']+=float(((predicted_actor-target).square()*wp).sum())
                    sums['active_error']+=float(((vm-target).square()*wp*active).sum())
                    sums['inactive_error']+=float(((vm-target).square()*wp*~active).sum())
                    sums['active_mass']+=float((wp*active).sum());sums['inactive_mass']+=float((wp*~active).sum())
                n=len(ids)
                result[split]=dict(n=n,posterior_rmse=math.sqrt(sums['posterior']/n),
                    uniform_rmse=math.sqrt(sums['uniform']/n),
                    actor_continue_fraction=sums['actor_continue']/n,
                    actor_strict_continue_fraction=sums['actor_strict_continue']/n,
                    plain_actor_rmse=math.sqrt(sums['plain_actor_error']/n),
                    call_actor_rmse=math.sqrt(sums['actor_call_error']/n),
                    choice_actor_rmse=math.sqrt(sums['choice_actor_error']/n),
                    selected_M_actor_rmse=math.sqrt(sums['active_error']/max(1e-30,sums['active_mass'])),
                    unused_M_actor_rmse=math.sqrt(sums['inactive_error']/max(1e-30,sums['inactive_mass'])))
            variants[name]=result
            event(stage='data_variant',candidate=name,seconds=time.perf_counter()-start,**result)
            atomic(OUT/'data_audit.json',dict(replay=len(rows),variants=variants,coverage=coverage,complete=False))
        for claim in sorted(set(r['last'] for r in rows)):
            ids=data.train[data.last[data.train]==claim]
            if not len(ids):continue
            actor=data.actor[ids]
            own=torch.where(actor[:,None]==0,data.x[ids],data.y[ids])
            opp=torch.where(actor[:,None]==0,data.y[ids],data.x[ids])
            cov={}
            for name,z in (('own',own),('opponent',opp)):
                z=z.double();z=z/z.norm(dim=1,keepdim=True).clamp_min(1e-30)
                eig=torch.linalg.eigvalsh(z.T@z).clamp_min(0).flip(0)
                energy=eig.cumsum(0)/eig.sum().clamp_min(1e-30)
                cov[name]=dict(numerical_rank=int((eig>eig[0]*1e-8).sum()),
                    energy99_dimensions=int(torch.searchsorted(energy,.99))+1,
                    participation_rank=float(eig.sum().square()/eig.square().sum()))
            coverage.append(dict(claim=claim,n_train=len(ids),**cov))
        atomic(OUT/'data_audit.json',dict(replay=len(rows),variants=variants,coverage=coverage,
            complete=True,seconds=time.perf_counter()-start,
            caveat='Range Gram spectra are a coverage diagnostic, not rank of the full gated blocker-aware fitting Jacobian.'))
        event(stage='data_audit_complete',claims=len(coverage),seconds=time.perf_counter()-start)


def fit_plain(a):
    """Remove the fitting-action confound: refit M for mandatory continuation."""
    import torch
    from scripts.pbs_sog_learning_lab import FitData, model
    from scripts.pbs_sog_matrix_value import MatrixValue
    d,t,c,initial,search=components(a)
    replay={r['key']:r for r in torch.load(LAB/'matrix_cycles_repeat/checkpoint.pt',map_location='cpu',weights_only=False)['replay']}
    fresh=None
    for cycle in range(17,21):
        fresh=torch.load(LAB/f'matrix_cycles_richer_20261122/labels_{cycle:02d}.pt',map_location='cpu',weights_only=False)
        replay.update({r['key']:r for r in fresh})
    rows=list(replay.values());assert len(rows)==47201
    data=FitData(model(d,t,c,'small'),rows,build_features=False)
    fresh_keys={r['key'] for r in fresh}
    ids=data.train[torch.tensor([rows[i]['key'] in fresh_keys for i in data.train.cpu().tolist()],device=d.device)]
    net=MatrixValue(d,t)
    with torch.no_grad():net.correction.copy_(initial.correction)
    opt=torch.optim.Adam(net.parameters(),lr=.003);torch.manual_seed(231723)
    steps=32000 if a.name=='fit_mandatory_long' else 4000
    candidate='mandatory_refit_long' if steps>4000 else 'mandatory_refit'
    curves=[];start=time.perf_counter()
    for step in range(steps+1):
        if step in (0,250,1000,2000,4000,8000,16000,32000):
            metrics={}
            with torch.no_grad():
                for name,inds in (('train',data.train),('heldout',data.valid)):
                    sums=0.;floor_mass=0.;floor_shortfall=0.;target_floor_shortfall=0.
                    for ix in inds.split(128):
                        pred=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix])
                        sums+=float(((pred-data.target[ix]).square()*data.posterior[ix]).sum())
                        actor=data.actor[ix,None]
                        opponent=torch.where(actor==0,data.y[ix],data.x[ix])
                        call=torch.bmm((net.call_utility*d[None])[data.last[ix]],opponent[:,:,None]).squeeze(-1)
                        call=call/(opponent@d.T).clamp_min(1e-30)
                        value=torch.where(actor==0,pred[:,:len(d)],pred[:,len(d):])
                        target=torch.where(actor==0,data.target[ix,:len(d)],data.target[ix,len(d):])
                        weight=torch.where(actor==0,data.posterior[ix,:len(d)],data.posterior[ix,len(d):])*2
                        floor_mass+=float(((value<call-1e-5)*weight).sum())
                        floor_shortfall+=float(((call-value).clamp_min(0)*weight).sum())
                        target_floor_shortfall+=float(((call-target).clamp_min(0)*weight).sum())
                    metrics[name]=math.sqrt(sums/len(inds))
                    metrics[name+'_call_floor']=dict(mass=floor_mass/len(inds),
                        mean_shortfall=floor_shortfall/len(inds),
                        target_mean_shortfall=target_floor_shortfall/len(inds))
            row=dict(step=step,seconds=time.perf_counter()-start,**metrics);curves.append(row)
            event(stage='mandatory_refit',candidate=candidate,**row)
        if step==steps:break
        ix=torch.cat((ids[torch.randint(len(ids),(64,),device=d.device)],data.train[torch.randint(len(data.train),(64,),device=d.device)]))
        pred=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(pred,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()+.001*net.correction.square().mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
    torch.save(dict(arch='matrix',model={'correction':net.correction.detach().cpu()},source=a.source,
        purpose=f'{steps} projected fitting updates for mandatory continuation on the same cycle21 replay'),OUT/(candidate+'.pt'))
    atomic(OUT/(candidate+'_fit.json'),dict(curves=curves,steps=steps,replay=len(rows),complete=True))
    event(stage='mandatory_refit_complete',candidate=candidate,seconds=time.perf_counter()-start)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['gate','opening','score','data','fit_plain'])
    p.add_argument('--source',default=SOURCE)
    p.add_argument('--name',default='explicit')
    p.add_argument('--rule',choices=['explicit','mandatory','greedy_requery','greedy_average'],default='explicit')
    p.add_argument('--payoff',default='learned')
    p.add_argument('--games',type=int,default=32)
    p.add_argument('--extra',type=int,default=4096)
    p.add_argument('--opening',type=int,default=4096)
    p.add_argument('--later',type=int,default=512)
    p.add_argument('--seed',type=int,default=2026112223)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.mode=='gate':gates(a)
        elif a.mode=='data':data_audit(a)
        elif a.mode=='fit_plain':fit_plain(a)
        else:candidate(a)
    except Exception:
        event(stage='failed',candidate=a.name,error=traceback.format_exc());raise


if __name__=='__main__':main()
