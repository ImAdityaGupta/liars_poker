"""Isolated frozen-model opening scale and fitting study (22 November).

Saved openings are atomic and reusable across score extensions. Search grows
only at the literal opening; later search and the normalized actual-policy D1
remain unchanged. Every score integrates compatible private deals exactly.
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
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts import run_pbs_sog as old
from scripts.pbs_sog import SOGPolicy, Solution, PolicyBlock, retain_growth_state, transfer_growth
from scripts.pbs_sog_opening_cache import OpeningBlock
from scripts.pbs_gsg_search import GSGTree, select_growth
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine, FastExplicitChoiceSearch
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_evaluation import play
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55

LAB = Path('artifacts/pbs_sog_learning_lab_20261121')
STUDY = LAB/'opening_idea_study_20261122'


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def event(**value):
    value['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    old.atomic(STUDY/'status.json', value)
    with (STUDY/'events.jsonl').open('a') as f:
        f.write(json.dumps(value)+'\n')
    print(json.dumps(value), flush=True)


def clean():
    gc.collect(); torch.cuda.empty_cache()


def load(a, d, t, c):
    state = torch.load(LAB/a.source, map_location='cpu', weights_only=False)
    net = model(d,t,c,'matrix_choice',state=state['model'])
    net.requires_grad_(False)
    return net


@torch.no_grad()
def gate(d,t,c,net):
    # The cache must preserve both played rows and all possible first handoffs.
    x=d.new_full((1,len(d)),1/len(d))
    q=FastExplicitChoiceSearch(d,t,net,extra_edges=0,updates=32).solve(0,x,x)
    q.metrics['gate']=True
    for seat in (0,1):
        full=PolicyBlock(q,seat);small=OpeningBlock(q,seat)
        for h in small.row_table:
            torch.testing.assert_close(small.rows(h),full.rows(h),rtol=0,atol=0)
        for h in small.summaries:
            a,b=small.summary(h,d.device),full.summary(h,d.device)
            torch.testing.assert_close(a.own,b.own,rtol=2e-5,atol=1e-8)
            torch.testing.assert_close(a.opponent_value,b.opponent_value,rtol=2e-5,atol=1e-6)
    event(stage='cache_gate_passed',histories=1+t.shape[-1],handoffs=t.shape[-1]+math.comb(t.shape[-1],2))


@torch.no_grad()
def opening(a,d,t,c,net,out):
    config=dict(source=a.source,payoff_sha256=hashlib.sha256(net.call_payoff.cpu().numpy().tobytes()).hexdigest(),
                base_depth=a.depth,extra_edges=a.extra,passes=2 if a.extra else 0,
                selection_updates=16,updates=a.updates,later_updates=512,later_extra_edges=4096,
                later_rule='resolve_after_own_action',scorer='normalized_actual_D1')
    if (out/'config.json').exists():
        assert json.loads((out/'config.json').read_text())==config
    else:old.atomic(out/'config.json',config)
    if (out/'opening.pt').exists():
        event(stage='opening_reused',candidate=a.name)
        return
    start=time.perf_counter();x=d.new_full((1,len(d)),1/len(d))
    ext=[];used=0;previous=None;stages=[];passes=config['passes']
    for stage in range(passes+1):
        tree=GSGTree(t.shape[-1],-1,0,d.device,a.depth,ext)
        free,total=torch.cuda.mem_get_info()
        # Empirical high-water estimate from a smaller tree. No deliberate OOM
        # against a suspended learner; the worker owns its existing allocations.
        if a.bytes_per_edge and tree.e*a.bytes_per_edge > free-2*2**30:
            event(stage='memory_gate',candidate=a.name,edges=tree.e,nodes=tree.n,
                  free_gib=free/2**30,estimated_gib=tree.e*a.bytes_per_edge/2**30)
            old.atomic(out/'memory_gate.json',dict(edges=tree.e,nodes=tree.n,free_gib=free/2**30,
                estimated_gib=tree.e*a.bytes_per_edge/2**30,bytes_per_edge=a.bytes_per_edge))
            return
        torch.cuda.reset_peak_memory_stats()
        build=time.perf_counter()
        e=FastExplicitChoiceEngine(tree,d,t,net=net,graph=True)
        e.compile(x,x)
        if previous is not None:
            transfer_growth(previous,e);del previous;previous=None;gc.collect()
        event(stage='compiled',candidate=a.name,growth_stage=stage,edges=tree.e,nodes=tree.n,
              compile_seconds=time.perf_counter()-build,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if stage<passes:
            e.advance(16)
            p,reach,v,br=e.inspect();ids=tree.boundary
            mass=((reach[0][:,ids]@d)*reach[1][:,ids]).sum(-1)
            mass=mass+.01*mass.sum(1,keepdim=True)/max(1,len(ids))
            new,cost,detail=select_growth(tree,mass,torch.zeros_like(mass),a.extra*(stage+1)//passes-used,8,share=0.)
            ext.extend(new);used+=cost
            stages.append(dict(edges=tree.e,added=cost,**detail))
            del p,reach,v,br,mass
            if new:
                previous=retain_growth_state(e);e.close();del e;clean();continue
        # Final fixed topology: reuse the same regrets across convergence probes.
        checkpoints=sorted(set([n for n in (128,256,1024,4096,a.updates) if n<=a.updates]))
        last=0;solve_seconds=0.
        for target in checkpoints:
            tic=time.perf_counter();e.advance(target-last);torch.cuda.synchronize()
            solve_seconds+=time.perf_counter()-tic;last=target
            if target==a.updates:e.close()
            q=Solution(e,0,None)
            joint=((x@d)*x).sum(-1)
            gap=float(sum((q.br[s][:,0]*x).sum(-1) for s in (0,1))/joint)
            value=float((q.values[0][:,0]*x).sum(-1)/joint)
            marginal=d.sum(1)/d.sum();p0=q.rows(0)[0]
            opening_probs=(p0*marginal[:,None]).sum(0).cpu().tolist()
            q.metrics=dict(seconds=time.perf_counter()-start,edges=tree.e,nodes=tree.n,updates=int(e.counter),
                stages=stages,terminal=False,entered_leaf_game_gap_mean=gap,root_p1_utility=value,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,solve_seconds=solve_seconds)
            if target==a.updates:
                # Distribution under the final average profile in the solved
                # surrogate game, not an opponent-independent coverage claim.
                cp=e.choice_average();coverage={}
                depths=torch.tensor([tree.masks[i].bit_count() for i in tree.boundary.cpu().tolist()],device=d.device)
                for depth in depths.unique().cpu().tolist():
                    pos=torch.where(depths==depth)[0];prob=0.;learned=0.
                    for begin in range(0,len(pos),8192):
                        ids=pos[begin:begin+8192];nodes=tree.boundary[ids]
                        rx,ry=q.reach[0][:,nodes],q.reach[1][:,nodes]
                        prob+=float(((rx@d)*ry).sum()/joint)
                        learned+=float((((rx*cp[ids,1][None])@d)*ry).sum()/joint)
                    coverage[str(depth)]=dict(nodes=len(pos),reach_probability=prob,learned_payoff_probability=learned)
                q.metrics['frontier_coverage']=coverage
                del cp
            detail=dict(candidate=a.name,stage='opening_checkpoint',target_updates=target,
                        opening_probabilities=opening_probs,**q.metrics)
            with (out/'opening_curve.jsonl').open('a') as f:f.write(json.dumps(detail)+'\n')
            event(**detail)
            if target==a.updates:
                blocks=[OpeningBlock(q,s) for s in (0,1)]
                old.save(out/'opening.pt',blocks)
                old.atomic(out/'opening_summary.json',detail)
                event(stage='opening_saved',candidate=a.name,bytes=(out/'opening.pt').stat().st_size,
                      seconds=time.perf_counter()-start,edges=tree.e,updates=target)
            del q;gc.collect()
        e.close();return


@torch.no_grad()
def score(a,d,t,c,net,out):
    assert (out/'opening.pt').exists(),'Build the opening first'
    config=json.loads((out/'config.json').read_text())
    digest=hashlib.sha256(net.call_payoff.cpu().numpy().tobytes()).hexdigest()
    assert digest==config['payoff_sha256'],'Opening and suffix must use the same frozen model'
    blocks=torch.load(out/'opening.pt',map_location='cpu',weights_only=False)
    assert all(b.metrics['updates']==config['updates'] for b in blocks)
    search=FastExplicitChoiceSearch(d,t,net,updates=512)
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    start=time.perf_counter();results={}
    for seat in (0,1):
        defender=SOGPolicy(search,seat,blocks[seat],max_blocks=256);attack=StableActualD1(defender)
        players=[attack,attack];players[seat]=defender
        controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed+seat,inference_rows=16384)
        saved=[r for r in rows(out/'matches.jsonl') if r['seat']==seat]
        assert [r['index'] for r in saved]==list(range(len(saved)))
        assert all(r['seed']==a.seed for r in saved)
        vals=[r['controlled'] for r in saved]
        for i in range(len(saved),a.games):
            before_solves=defender.solves;before_seconds=defender.seconds;game_start=time.perf_counter()
            rng=np.random.default_rng(a.seed+seat*10000+i+50000000)
            controls.generator.manual_seed(a.seed+seat*10000+i+70000000)
            record=play(d,t,players,rng,control=controls,tracked=seat);vals.append(record['controlled'])
            record.update(seconds=time.perf_counter()-game_start,new_solves=defender.solves-before_solves,
                          resolver_seconds=defender.seconds-before_seconds)
            with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(dict(seat=seat,index=i,seed=a.seed,**record))+'\n')
            event(stage='evaluation',candidate=a.name,seat=seat,completed=i+1,requested=a.games,
                  score=old.stats(vals),seconds=time.perf_counter()-start)
        results[f'P{seat+1}']=old.stats(vals)
        del defender,attack,players,controls;clean()
    gap=100-sum(v['win_percent'] for v in results.values())
    half=math.hypot(*[(v['ci95'][1]-v['ci95'][0])/2 for v in results.values()])
    result=dict(scores=results,gap=gap,gap_ci=[gap-half,gap+half],seed=a.seed,
        seconds=time.perf_counter()-start,config=json.loads((out/'config.json').read_text()),
        opening_metrics=blocks[0].metrics)
    old.atomic(out/'result.json',result);event(stage='score_complete',candidate=a.name,**result)


def main(a):
    STUDY.mkdir(exist_ok=True);out=STUDY/a.name;out.mkdir(exist_ok=True)
    d,t,c=setup();net=load(a,d,t,c)
    if a.mode=='gate':gate(d,t,c,net)
    elif a.mode=='opening':opening(a,d,t,c,net,out)
    else:score(a,d,t,c,net,out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['gate','opening','score'])
    p.add_argument('--name',required=True);p.add_argument('--source',required=True)
    p.add_argument('--depth',type=int,default=2);p.add_argument('--extra',type=int,default=4096)
    p.add_argument('--updates',type=int,default=4096);p.add_argument('--games',type=int,default=128)
    p.add_argument('--seed',type=int,default=2026112223);p.add_argument('--bytes-per-edge',type=float,default=0)
    args=p.parse_args()
    try:main(args)
    except Exception:event(stage='failed',candidate=args.name,error=traceback.format_exc());raise
