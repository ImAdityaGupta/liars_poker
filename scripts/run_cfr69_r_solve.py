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
import subprocess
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
    ap.add_argument('--extension-after',type=int,default=2000)
    ap.add_argument('--extension-microbatches',type=int,default=3)
    ap.add_argument('--evaluation-config',help='JSON evaluator arguments, run synchronously at publication boundaries')
    ap.add_argument('--compare-snapshot',help='Original 2000-update average policy for reconstruction comparison')
    ap.add_argument('--tune-extension-batches',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(1)
    root=Path(args.root);out=root/f'solve_{args.series_tag}{args.meta:02d}';out.mkdir(parents=True,exist_ok=True)
    menu=json.loads(Path(args.menu_manifest).read_text()) if args.menu_manifest else None
    labels=([x['name'] for x in menu['dense']]+['CALL']+[x['name'] for x in menu['responders']]) if menu else ['B','CALL']+[f'D1(R{i:02d})' for i in range(1,args.meta)]
    menu_identity=hashlib.sha256(json.dumps(menu,sort_keys=True).encode()).hexdigest() if menu else None
    save_json(out/'config.json',vars(args)|dict(menu=labels,
              microbatch_schedule=f'2 before 1000; 3 before {args.extension_after}; {args.extension_microbatches} thereafter',seed=20262000+args.meta))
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
        elif args.evaluation_config:
            raise ValueError('Refusing to resume a different meta iteration')
        del state
    def save():
        state={name:getattr(solver,name).cpu() for name in names}
        state.update(meta=args.meta,iteration=solver.iteration,menu_options=store.menu_options,
                     menu_identity=menu_identity,
                     numpy_rng=solver.rng.bit_generator.state,cuda_rng=torch.cuda.get_rng_state())
        temp=checkpoint.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,checkpoint)
    if args.evaluation_config and args.compare_snapshot and solver.iteration==0:
        # Validate simultaneous solver/evaluator GPU residency before spending an hour reconstructing.
        config=json.loads(Path(args.evaluation_config).read_text())
        config.update(games=1024,only='D1')
        cmd=[sys.executable,'scripts/evaluate_cfr69_r.py','--blueprint',args.blueprint,
             '--snapshot',args.compare_snapshot,'--output',str(root/'evaluation_smoke')]
        for key,value in config.items():cmd.extend(['--'+key.replace('_','-'),str(value)])
        torch.cuda.empty_cache()
        subprocess.run(cmd,check=True)
    def publish():
        snapshot=out/f'snapshot_{solver.iteration:05d}'
        solver.export_p2(snapshot)
        if menu:
            path=snapshot/'complete.json'
            info=json.loads(path.read_text());info.update(suffix_policy=args.blueprint,
                suffix_blobs_sha256=menu['suffix_blobs_sha256'],series=args.series_tag,menu=labels)
            save_json(path,info)
        if args.compare_snapshot and solver.iteration==args.extension_after:
            comparison={}
            for name in ('p2_first.npy','p2_second_packed.npy'):
                old=np.load(Path(args.compare_snapshot)/name,mmap_mode='r').reshape(-1)
                new=np.load(snapshot/name,mmap_mode='r').reshape(-1)
                assert old.shape==new.shape
                maximum=total=0.
                for at in range(0,len(old),1000000):
                    delta=np.abs(old[at:at+1000000]-new[at:at+1000000])
                    maximum=max(maximum,float(delta.max()));total+=float(delta.sum(dtype=np.float64))
                comparison[name]=dict(max_abs_difference=maximum,mean_abs_difference=total/len(old))
            save_json(out/'reconstruction_comparison.json',comparison)
        if args.evaluation_config:
            config=json.loads(Path(args.evaluation_config).read_text())
            ev=root/f'evaluation_{args.series_tag}{args.meta:02d}'/'curve'/snapshot.name
            cmd=[sys.executable,'scripts/evaluate_cfr69_r.py','--blueprint',args.blueprint,
                 '--snapshot',str(snapshot),'--output',str(ev)]
            for key,value in config.items():cmd.extend(['--'+key.replace('_','-'),str(value)])
            save_json(out/'progress.json',dict(status='evaluating',completed=solver.iteration,total=args.updates,started=start))
            # Keep continuation tables loaded; evaluation has its own RNG and cannot change training draws.
            torch.cuda.empty_cache()
            subprocess.run(cmd,check=True)
    # Recover a publication interrupted after its checkpoint was saved.
    if args.evaluation_config and solver.iteration and solver.iteration%args.snapshot_every==0:
        publish()
    with (out/'updates.jsonl').open('a',buffering=1) as log:
        while solver.iteration<args.updates:
            if args.tune_extension_batches and solver.iteration in (100,args.extension_after):
                sweep=root/f'batch_sweep_{solver.iteration:05d}.json'
                if not sweep.exists() or json.loads(sweep.read_text()).get('status')!='complete':
                    save()
                    save_json(out/'progress.json',dict(status='batch_sweep',completed=solver.iteration,total=args.updates,started=start))
                    from scripts.tune_cfr69_rho_batches import tune
                    tune(solver,root,args.batch*args.extension_microbatches)
            microbatches=(2 if solver.iteration<1000 else
                          3 if solver.iteration<args.extension_after else args.extension_microbatches)
            batch=args.batch
            selected=root/'selected_extension_batch.json'
            if args.tune_extension_batches and solver.iteration>=args.extension_after and selected.exists():
                config=json.loads(selected.read_text());batch=config['batch'];microbatches=config['microbatches']
                assert batch*microbatches==args.batch*args.extension_microbatches
            record=solver.update(batch,microbatches,2000000,524288)
            record.update(batch=batch,microbatches=microbatches,deals_per_phase=batch*microbatches)
            record.update(elapsed_seconds=time.time()-start,menu_options=store.menu_options)
            log.write(json.dumps(record)+'\n')
            save_json(out/'progress.json',dict(status='running',completed=solver.iteration,total=args.updates,
                       started=start,last=record,updated=time.time()))
            if solver.iteration%100==0 or solver.iteration==args.updates: save()
            if solver.iteration%args.snapshot_every==0 or solver.iteration==args.updates:
                publish()
            if solver.iteration%10==0: print(json.dumps(record),flush=True)
    save_json(out/'complete.json',dict(iteration=solver.iteration,seconds=time.time()-start,menu_options=store.menu_options))
    save_json(out/'progress.json',dict(status='complete',completed=solver.iteration,total=args.updates))


if __name__=='__main__':main()
