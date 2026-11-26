"""Measure single-expansion gains versus matched extra solving on the same state."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from scripts.pbs18_persistent import ExactCompletion, load_checkpoint, grow
from scripts.pbs18_selection import exact_frontiers, selection_scores, candidates
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs18_persistent import atomic, sync


@torch.no_grad()
def main(a):
    torch.set_num_threads(4);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Choose a fresh output')
    first,ext=load_checkpoint(a.checkpoint,'cuda',graph=False);d,t=first.d,first.truth
    exact=ExactCompletion(d,t)
    start=time.perf_counter();info=exact_frontiers(first,exact,verify=True)
    restricted,_=selection_scores(first,'restricted',exact)
    masks,costs,valid=candidates(first.tree,a.max_depth)
    vectors=dict(reach=info['reach'][0],restricted=np.array([.5,.25,.25])@restricted,
                 exact_reach=np.array([.5,.25,.25])@info['reach'],damage=info['damage'].sum(0))
    ids=set()
    for v in vectors.values():
        ranked=[int(i) for i in np.argsort(-v,kind='stable') if valid[i]]
        ids.update(ranked[:a.top])
    remaining=[int(i) for i in np.argsort(costs,kind='stable') if valid[i] and i not in ids]
    if remaining:
        ids.update(remaining[j] for j in np.linspace(0,len(remaining)-1,min(a.extra,len(remaining)),dtype=int))
    selected=sorted(ids)
    shortlist=[dict(history=int(masks[i]),cost=int(costs[i]),ply=int(masks[i]).bit_count(),
                    scores={k:float(v[i]) for k,v in vectors.items()}) for i in selected]
    manifest=dict(vars(a),anchor_edges=first.tree.e,shortlist=shortlist,
                  selection_seconds=time.perf_counter()-start,anchor_score=exact.score(first),
                  candidates=int(valid.sum()),root_gain=info['root_gain'])
    atomic(out/'manifest.json',manifest)
    first.close();del first;gc.collect();rows=[];baseline={}
    def event(stage,**kw):
        row=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)
        atomic(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    # One common unchanged-tree control; every trial reloads the same checkpoint.
    for case in [None]+shortlist:
        e,ext=load_checkpoint(a.checkpoint,'cuda',graph=False)
        add=[] if case is None else [case['history']]
        tic=time.perf_counter()
        e=grow(e,GSGTree(t.shape[-1],-1,0,d.device,2,ext+add),'reset_average',graph=True)
        sync(d);setup=time.perf_counter()-tic;seconds=0.;done=0
        for count in a.checkpoints:
            tic=time.perf_counter();e.advance(count-done);sync(d);seconds+=time.perf_counter()-tic;done=count
            score=exact.score(e)
            if case is None:baseline[count]=score['gap_percent']
            row=dict(history=None if case is None else case['history'],updates=count,edges=e.tree.e,
                     added_edges=0 if case is None else case['cost'],
                     scores={} if case is None else case['scores'],
                     setup_seconds=setup,solve_seconds=seconds,
                     improvement_pp=baseline[count]-score['gap_percent'],**score)
            rows.append(row);atomic(out/'results.json',dict(manifest=manifest,rows=rows));event('scored',**row)
        e.close();del e;exact.cache.clear();gc.collect()
    event('complete',trials=len(shortlist),seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--top',type=int,default=4);p.add_argument('--extra',type=int,default=6)
    p.add_argument('--max-depth',type=int,default=12);p.add_argument('--checkpoints',type=int,nargs='+',default=[256,1024])
    a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.output).mkdir(parents=True,exist_ok=True)
        atomic(Path(a.output)/'status.json',dict(stage='failed',error=traceback.format_exc()))
        raise
