"""Fresh own-D1/H152 screens with shared trajectory seeds across candidates."""
import argparse,gc,json,os,sys,time,traceback,shutil
import faulthandler
if __name__=='__main__':faulthandler.dump_traceback_later(60,repeat=True)
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts import run_pbs_sog as old
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf,ActorFloorLeaf
from scripts.pbs_sog import SOGSearch
from scripts.pbs_sog_call_search import DirectCallSearch
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_sog_stable_d1 import StableActualD1
ROOTOUT=Path('artifacts/pbs_sog_learning_lab_20261121')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md')

class BlendLeaf:
    def __init__(self,net,alpha):self.net,self.alpha=net,alpha
    def __getattr__(self,name):return getattr(self.net,name)
    def compose(self,raw,c0,c1,m0,m1):
        values=self.net.compose(raw,c0,c1,m0,m1)
        return tuple((1-self.alpha)*base+self.alpha*v for base,v in zip((c0,c1),values))
def main(a):
    if a.launch:
        import subprocess
        with (ROOTOUT/'evaluation.log').open('a') as f:q=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],stdout=f,stderr=f,start_new_session=True,stdin=subprocess.DEVNULL)
        print(q.pid);return
    started=time.perf_counter()
    def initialized(stage):
        print(json.dumps(dict(stage='initialization',component=stage,seconds=time.perf_counter()-started,
                              utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))),flush=True)
    initialized('start');d,t,c=setup();initialized('game')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy');initialized('hybrid_control');old.REPORT=REPORT
    if not a.legacy_d1:old.ActualD1=StableActualD1
    faulthandler.cancel_dump_traceback_later()
    for original_tag in a.models.split(','):
        tag=original_tag+('' if a.solver=='alternate' else '_simultaneous')+('' if a.blend==1 else f'_blend{a.blend:g}')+('_floor' if a.call_floor else '')+('' if a.extra_edges==4096 else f'_edges{a.extra_edges}')
        if a.call_floor:tag+='_floorNumerics2'
        if a.explicit_choice:tag+='_explicit'
        if a.range_alpha is not None:tag+=f'_range{a.range_alpha:g}'
        if a.bound_mode!='frozen_br':tag+='_'+a.bound_mode
        if a.opening_model:tag+='_opening_'+a.opening_model
        if a.cache_blocks!=16:tag+=f'_cache{a.cache_blocks}'
        if not a.legacy_d1:tag+='_stableD1'
        tag+=a.tag_suffix
        old.OUT=ROOTOUT/'evaluations'/tag;old.OUT.mkdir(parents=True,exist_ok=True)
        state=None if original_tag in ('call_direct','half_direct') else torch.load(ROOTOUT/f'{original_tag}.pt',map_location='cpu',weights_only=False)
        net=model(d,t,c,'small' if state is None else state['arch'],state=None if state is None else state['model']);net.requires_grad_(False)
        old.log(stage='candidate_start',tag=tag,parameters=sum(p.numel() for p in net.parameters()),heldout=state.get('valid') if state else None)
        old.report(f'Fresh evaluation of `{tag}`; actual deterministic average policy,4096 opening/512 later updates; {a.extra_edges} extra growth edges. Common independent trajectory seeds across candidates. D1 attacks each candidate itself.')
        cls=SOGSearch
        if a.solver=='simultaneous':
            from scripts.pbs_sog_simultaneous import SimultaneousSearch
            cls=SimultaneousSearch
        leaf=net if a.blend==1 else BlendLeaf(net,a.blend)
        if a.call_floor:leaf=ActorFloorLeaf(leaf)
        if original_tag=='call_direct':
            assert a.solver=='alternate' and a.blend==1 and not a.call_floor
            cls=DirectCallSearch;leaf=CallLeaf(net)
        elif original_tag=='half_direct':
            assert a.solver=='alternate' and a.blend==1 and not a.call_floor and not a.explicit_choice
            leaf=None
        elif state['arch']=='bayesian_matrix':
            assert a.solver=='alternate' and a.blend==1 and not a.call_floor and a.explicit_choice
            from scripts.pbs_sog_bayesian_choice import BayesianChoiceSearch
            cls=BayesianChoiceSearch;leaf=net
        elif state['arch'] in ('matrix','matrix_choice'):
            assert a.solver=='alternate' and a.blend==1 and not a.call_floor
            from scripts.pbs_sog_matrix_value import MatrixSearch,ChoiceMatrixSearch
            cls=MatrixSearch if state['arch']=='matrix' else ChoiceMatrixSearch;leaf=net
            if a.explicit_choice:
                assert state['arch']=='matrix_choice'
                from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch as ExplicitChoiceSearch
                cls=ExplicitChoiceSearch
        elif a.explicit_choice:raise ValueError('Explicit choice requires a fitted choice matrix')
        search_kw={};original_policy=old.SOGPolicy
        if a.range_alpha is not None or a.bound_mode!='frozen_br':
            assert not a.explicit_choice and a.solver=='alternate' and not a.opening_model
            assert original_tag=='call_direct' or state['arch'] not in ('matrix','matrix_choice')
            from scripts.pbs_sog_range_mixture import RangeMixtureSearch,RangeMixturePolicy
            cls=RangeMixtureSearch;old.SOGPolicy=RangeMixturePolicy
            search_kw=dict(alpha=1. if a.range_alpha is None else a.range_alpha,bound_mode=a.bound_mode,direct_call=original_tag=='call_direct')
        if a.cache_blocks!=16:
            from functools import partial
            old.SOGPolicy=partial(old.SOGPolicy,max_blocks=a.cache_blocks)
        recipe=dict(model=original_tag,solver=a.solver,blend=a.blend,call_floor=a.call_floor,extra_edges=a.extra_edges,opening=4096,later=512,seed=a.seed,opening_model=a.opening_model,explicit_choice=a.explicit_choice,range_alpha=a.range_alpha,bound_mode=a.bound_mode)
        recipe['d1_numerics']='legacy' if a.legacy_d1 else 'normalized_earliest_tie_1e-12'
        if a.call_floor:recipe['floor_numerics']='bounded_call_ignore_roundoff_mean_v2'
        old.atomic(old.OUT/'recipe.json',recipe)
        if a.extend_from:
            source=ROOTOUT/'evaluations'/a.extend_from
            assert source.resolve()!=old.OUT.resolve() and len(a.models.split(','))==1
            previous=json.loads((source/'recipe.json').read_text())
            previous.setdefault('d1_numerics','legacy')
            assert all(previous.get(k,v if v in (None,False) else None)==v for k,v in recipe.items()),'Cannot merge different policy recipes/seeds or D1 numerics'
            if not (old.OUT/'matches.jsonl').exists():
                shutil.copyfile(source/'matches.jsonl',old.OUT/'matches.jsonl')
            old.atomic(old.OUT/'extension.json',dict(source=str(source),target_games=a.d1_games,note='Original trajectories retained; new independent indices appended. Runtime excludes prior scoring.'))
        search=cls(d,t,leaf,updates=512,extra_edges=a.extra_edges,progress=lambda v:old.log(stage='search',tag=tag,**v),**search_kw)
        x=d.new_full((1,len(d)),1/len(d))
        opening_search=search;opening_net=None
        if a.opening_model:
            assert a.solver=='alternate' and a.blend==1 and not a.call_floor
            opening_state=None if a.opening_model=='call_direct' else torch.load(ROOTOUT/f'{a.opening_model}.pt',map_location='cpu',weights_only=False)
            opening_net=model(d,t,c,'small' if opening_state is None else opening_state['arch'],state=None if opening_state is None else opening_state['model'])
            opening_cls=DirectCallSearch if opening_state is None else SOGSearch
            opening_search=opening_cls(d,t,CallLeaf(opening_net) if opening_state is None else opening_net,updates=512,extra_edges=a.extra_edges)
        with torch.no_grad():opening=opening_search.solve(0,x,x,updates=4096)
        with torch.no_grad():
            rows=opening.rows(0)[0]
            if a.extend_from:
                expected=torch.load(source/'opening_rows.pt',map_location=rows.device,weights_only=False)
                torch.testing.assert_close(rows,expected,rtol=0,atol=0)
                old.log(stage='extension_opening_parity',bit_exact=True,source=str(source))
            masses=(rows*(d.sum(1)/d.sum())[:,None]).sum(0)
            old.save(old.OUT/'opening_rows.pt',rows.cpu())
            old.atomic(old.OUT/'opening_summary.json',dict(metrics=opening.metrics,action_probabilities=masses.cpu().tolist()))
        rng=np.random.default_rng(a.seed)
        if not a.d1_only:old.evaluate(a,d,t,net,rng,-1,hybrid,shared=(search,opening))
        old.evaluate(a,d,t,net,rng,-1,hybrid,'D1',shared=(search,opening))
        old.SOGPolicy=original_policy
        del opening,opening_search,opening_net,search,net,state;gc.collect();torch.cuda.empty_cache()
    old.log(stage='complete',models=a.models)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--models',required=True)
    p.add_argument('--d1-only',action='store_true');p.add_argument('--d1-games',type=int,default=32);p.add_argument('--eval-games',type=int,default=16)
    p.add_argument('--seed',type=int,default=2026112103)
    p.add_argument('--solver',choices=['alternate','simultaneous'],default='alternate')
    p.add_argument('--call-floor',action='store_true')
    p.add_argument('--explicit-choice',action='store_true')
    p.add_argument('--range-alpha',type=float,default=None)
    p.add_argument('--bound-mode',choices=['frozen_br','mean_cf'],default='frozen_br')
    p.add_argument('--extra-edges',type=int,default=4096)
    p.add_argument('--opening-model',default=None,help='Diagnostic: use this model only for the shared initial solve; later resolves use --models.')
    p.add_argument('--tag-suffix',default='');p.add_argument('--extend-from',default=None)
    p.add_argument('--cache-blocks',type=int,default=16,help='CPU cache capacity; changes recomputation cost, not policy.')
    p.add_argument('--legacy-d1',action='store_true',help='Reproduce the original unnormalized evaluator; scores use separate tags.')
    p.add_argument('--blend',type=float,default=1.);a=p.parse_args();assert 0<=a.blend<=1
    if a.range_alpha is not None:assert 0<=a.range_alpha<=1
    try:main(a)
    except Exception:print(traceback.format_exc(),flush=True);raise
