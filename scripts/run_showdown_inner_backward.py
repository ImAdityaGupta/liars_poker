"""Bounded fixed-menu inner-solver experiment. Production files are read only."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
import numpy as np
import torch
from scripts.showdown_four_meta_core import Game,load,Columns,read_json,write_json
from scripts.showdown_inner_backward import EarlyAverage,best_response
from liars_poker.training.prefix_storage import load_prefix,save_prefix


def export(avg,baseline,out,seat):
    out.mkdir(parents=True,exist_ok=True);state=load_prefix(baseline)
    for d in range(seat,4,2):state['average'][d]=avg.tables[d].cpu()
    for name in ('metadata.json','blobs.npz'):
        if not (out/name).exists():os.link(baseline/name,out/name)
    save_prefix(out,state,store=out.parent/'.policy_components')


@torch.inference_mode()
def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=30);p.add_argument('--batch',type=int,default=512)
    p.add_argument('--menu',choices=['single','full'],default='full');a=p.parse_args()
    root=a.root;out=root/('inner_backward_20261102/'+a.menu);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with (root/'rotation_owner.lock').open('a') as l1,(root/'owner.lock').open('a') as l2,(root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for l in (l1,l2,l3):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def log(**row):
            row['time']=time.time();write_json(out/'progress.json',row)
            with (out/'trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        log(stage='loading')
        baseline=root/'baseline';g=Game(load(baseline));spec=read_json(root/'solves/p1_04/complete.json')
        paths=[root/'columns/d1_p1_03'] if a.menu=='single' else list(map(Path,spec['columns']))
        store=Columns(g,paths);staged=store.stage_single_column()
        def leaves(lo,hi,m):
            if staged:return store.gpu_values[lo:hi]
            return torch.as_tensor(store.arrays[m][lo:hi],device=g.device)
        avg=EarlyAverage(g,len(paths),1)
        # Warm-start from the current candidate's early policy. Store realization
        # weights, including own earlier action probabilities; menu starts uniform.
        state=load_prefix(Path(spec['policy']),device=g.device)
        for dst,src in zip(avg.tables,state['average']):dst.copy_(src)
        del state
        # First measure its exact worst menu-aware early attack. This lower bound
        # does not need a stored opponent/menu average from the old CFR solve.
        timings=[];initial=None
        for batch in sorted(set((256,a.batch,2048))):
            test=best_response(avg,leaves,1,batch=batch)
            if initial is not None:assert abs(test['utility']-initial['utility'])<1e-8
            timings.append(dict(batch=batch,seconds=test['seconds'],utility=test['utility']))
            initial=test
        a.batch=min(timings,key=lambda r:r['seconds'])['batch']
        log(stage='batch_sweep',results=timings,selected=a.batch)
        log(stage='candidate_baseline',p1_lower=(1-initial['utility'])/2,seconds=initial['seconds'],columns=[str(p) for p in paths])
        # Seed target with its current behavioral policy, correctly converted to
        # realization weights. Seed the opponent with the exact response just found.
        avg.realize(batch=a.batch)
        for d in (1,3):avg.tables[d].zero_()
        if avg.menu is not None:avg.menu.zero_()
        avg.add(1,initial['actions'],initial['menu_actions'],batch=a.batch)
        rows=[];started=time.perf_counter()
        for i in range(a.iterations+1):
            br=[best_response(avg,leaves,s,batch=a.batch) for s in (0,1)]
            row=dict(iteration=i,p1_lower=(1-br[1]['utility'])/2,p1_upper=(1+br[0]['utility'])/2,
                     gap=(br[0]['utility']+br[1]['utility'])/2,br_seconds=[b['seconds'] for b in br],elapsed_s=time.perf_counter()-started)
            assert row['gap']>=-1e-6
            rows.append(row);log(stage='inner_solve',**row)
            if i in (10,30,a.iterations):export(avg,baseline,out/f'policy_{i:05d}',0)
            if i==a.iterations:break
            for s in (0,1):avg.add(s,br[s]['actions'],br[s]['menu_actions'],batch=a.batch)
        write_json(out/'summary.json',dict(rows=rows,initial_candidate_lower=(1-initial['utility'])/2,columns=[str(p) for p in paths],definition='Exact bounds in estimated fixed-menu game; gap in win-probability units'))
        del avg,br,initial;store.close();del store;gc.collect();torch.cuda.empty_cache()
        from scripts.run_showdown_four_meta import evaluate
        config=dict(eval_games=1048576,seed=20261102)
        evaluate(out,'candidate_p1_04_own_d1',Path(spec['policy']),0,config,float('inf'))
        evaluate(out,'inner_final_own_d1',out/f'policy_{a.iterations:05d}',0,config,float('inf'))
        log(stage='complete',summary=read_json(out/'summary.json'))


if __name__=='__main__':main()
