"""Cheap real-policy screen: matched two-ply openings, saved and reusable."""
import argparse
import json
import shutil
import time
import traceback
from pathlib import Path
from scripts.run_pbs_context_research import ROOT,LAB,OUT as RESEARCH,read,atomic,sha,clean
from scripts.run_pbs_m_structure import SOURCE

OUT=RESEARCH/'policy2'


def event(**v):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v)
    atomic(OUT/'status.json',v);atomic(RESEARCH/'status.json',dict(v,study='two_ply_policy_screen'))
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def path_for(arm):
    if arm=='original':return SOURCE
    if arm.startswith('focus_'):return RESEARCH/'range_focus'/f'{arm[6:]}.pt'
    return RESEARCH/'multirange'/f'{arm}.pt'


def identity(arm):
    names=('pbs_context_m.py','pbs_context_engine.py','pbs_large_choice.py','pbs_large_tree.py',
           'pbs_large_search.py','pbs_sog_committed.py','run_pbs_m_structure.py','run_pbs_context_policy.py')
    return dict(arm=arm,matrix_sha=sha(path_for(arm)),depth=2,updates=4096,opening_extra=0,
        later_depth=2,later_updates=512,later_extra=4096,gadget_alpha=1.,commit_to_frontier=True,
        code={n:sha(ROOT/'scripts'/n) for n in names})


def setup_model(arm):
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_context_m import load_context
    from scripts.pbs_m_structure import load_model
    d,t,c=setup()
    net=load_model(SOURCE,d,t,c) if arm=='original' else load_context(path_for(arm),d,t,c)
    return d,t,c,net


def engine(net):
    from scripts.pbs_context_m import ContextM
    from scripts.pbs_context_engine import ContextEngine
    from scripts.pbs_range_m_engine import RangeChoiceEngine
    from scripts.pbs_large_choice import LargeChoiceEngine
    return ContextEngine if isinstance(net,ContextM) else RangeChoiceEngine if getattr(net,'kind',None)=='ranges' else LargeChoiceEngine


def build(arm):
    import torch
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_choice_export import export_large_engine
    from scripts.pbs_sog_committed import save_plan
    folder=OUT/arm/'opening';ident=identity(arm)
    if (folder/'complete.json').exists():assert read(folder/'complete.json')['identity']==ident;return
    assert shutil.disk_usage(RESEARCH).free>300*2**20,'Do not exhaust remaining disk'
    d,t,c,net=setup_model(arm)
    with torch.no_grad():
        tree=LargeTree(t.shape[-1],-1,0,d.device,2,[])
        e=engine(net)(tree,d,t,net=net,graph=True)
        x=d.new_full((1,len(d)),1/len(d));e.compile(x,x);start=time.perf_counter()
        for end in range(256,4097,256):
            e.advance(256);torch.cuda.synchronize()
            event(stage='opening_cfr',arm=arm,depth=2,update=end,updates=4096,edges=tree.e,seconds=time.perf_counter()-start)
        plan=export_large_engine(e,0,dict(arm=arm,depth=2,updates=4096,edges=tree.e,seconds=time.perf_counter()-start))
        save_plan(folder,plan,ident)
        event(stage='opening_saved',arm=arm,seconds=time.perf_counter()-start)


def score(arm,games):
    # Reuse the exact scorer; redirects and engine substitution are process-local.
    from scripts import run_pbs_m_structure as scorer
    from scripts import pbs_large_search as search
    d,t,c,net=setup_model(arm);cls=engine(net);del d,t,c,net;clean()
    old=search.LargeChoiceEngine;search.LargeChoiceEngine=cls
    scorer.OUT=OUT;scorer.policy_identity=identity;scorer.event=event
    scorer.setup=lambda _path=None:setup_model(arm)
    try:scorer.score(arm,games)
    finally:search.LargeChoiceEngine=old


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['build','score']);p.add_argument('--arm',required=True);p.add_argument('--games',type=int,default=32);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    try:
        if a.task=='build':build(a.arm)
        else:score(a.arm,a.games)
        event(stage='policy_task_complete',arm=a.arm,task=a.task)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
