"""Durable four-action R CFR+ training on complete, real continuation columns."""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import FourValueStore,save_json
from scripts.cfr69_p2_four_solver import FourActionCFR
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from liars_poker.serialization import load_policy


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True)
    ap.add_argument('--meta',type=int,required=True)
    ap.add_argument('--blueprint',required=True)
    ap.add_argument('--updates',type=int,default=2000)
    ap.add_argument('--batch',type=int,default=32768)
    ap.add_argument('--snapshot-every',type=int,default=500)
    ap.add_argument('--menu-manifest',help='Explicit dense/responder columns for a frozen continuation')
    ap.add_argument('--series-tag',default='r')
    args=ap.parse_args()
    torch.set_num_threads(1)
    root=Path(args.root);out=root/f'solve_{args.series_tag}{args.meta:02d}';out.mkdir(parents=True,exist_ok=True)
    menu=json.loads(Path(args.menu_manifest).read_text()) if args.menu_manifest else None
    labels=([x['name'] for x in menu['dense']]+['CALL']+[x['name'] for x in menu['responders']]) if menu else ['B','CALL']+[f'D1(R{i:02d})' for i in range(1,args.meta)]
    menu_identity=hashlib.sha256(json.dumps(menu,sort_keys=True).encode()).hexdigest() if menu else None
    save_json(out/'config.json',vars(args)|dict(menu=labels,
              microbatch_schedule='2x1000,3x1000',seed=20262000+args.meta))
    start=time.time()
    save_json(out/'progress.json',dict(status='loading',completed=0,total=args.updates,started=start))
    engine=BatchedOpeningRollout(args.blueprint,'cuda')
    _,spec=load_policy(args.blueprint)
    pairs,weights=deal_distribution(spec,engine.hands)
    public=np.asarray(list(combinations(range(69),4)),np.uint8)
    store=FourValueStore(69,126,pairs,engine.truth.cpu().numpy(),public[:,-1],
                         'artifacts/cfr69_four_store.so',threads=32,include_j=False,
                         dense_columns=len(menu['dense']) if menu else None)
    if menu:
        for slot,col in enumerate(menu['dense']):store.load(col['path'],slot=slot)
        for col in menu['responders']:store.load(col['path'])
        for source in store.sources:
            if source['source']['hashes'].get(str(Path(args.blueprint)/'blobs.npz'))!=menu['suffix_blobs_sha256']:
                raise ValueError('A menu column uses a different defender suffix')
    else:
        store.load(root/'column_b/column',slot=0)
        for i in range(1,args.meta): store.load(root/f'column_d1_r{i:02d}/column')
    solver=FourActionCFR(engine,pairs,weights,store,seed=20262000+args.meta,cached_opponent=True)
    names=[f'{n}_regret' for n in ('open','response','menu','first','second')]+['first_average','second_average']
    checkpoint=root/'rolling_checkpoint.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['meta']==args.meta:
            if state['menu_options']!=store.menu_options: raise ValueError('Checkpoint menu changed')
            if menu and state.get('menu_identity')!=menu_identity:raise ValueError('Checkpoint column identity changed')
            for name in names: getattr(solver,name).copy_(state[name])
            solver.iteration=state['iteration'];solver.rng.bit_generator.state=state['numpy_rng']
            torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    def save():
        state={name:getattr(solver,name).cpu() for name in names}
        state.update(meta=args.meta,iteration=solver.iteration,menu_options=store.menu_options,
                     menu_identity=menu_identity,
                     numpy_rng=solver.rng.bit_generator.state,cuda_rng=torch.cuda.get_rng_state())
        temp=checkpoint.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,checkpoint)
    with (out/'updates.jsonl').open('a',buffering=1) as log:
        while solver.iteration<args.updates:
            record=solver.update(args.batch,2 if solver.iteration<1000 else 3,2000000,524288)
            record.update(elapsed_seconds=time.time()-start,menu_options=store.menu_options)
            log.write(json.dumps(record)+'\n')
            save_json(out/'progress.json',dict(status='running',completed=solver.iteration,total=args.updates,
                       started=start,last=record,updated=time.time()))
            if solver.iteration%100==0 or solver.iteration==args.updates: save()
            if solver.iteration%args.snapshot_every==0 or solver.iteration==args.updates:
                solver.export_p2(out/f'snapshot_{solver.iteration:05d}')
                if menu:
                    path=out/f'snapshot_{solver.iteration:05d}'/'complete.json'
                    info=json.loads(path.read_text());info.update(suffix_policy=args.blueprint,
                        suffix_blobs_sha256=menu['suffix_blobs_sha256'],series=args.series_tag,menu=labels)
                    save_json(path,info)
            if solver.iteration%10==0: print(json.dumps(record),flush=True)
    save_json(out/'complete.json',dict(iteration=solver.iteration,seconds=time.time()-start,menu_options=store.menu_options))
    save_json(out/'progress.json',dict(status='complete',completed=solver.iteration,total=args.updates))


if __name__=='__main__':main()
