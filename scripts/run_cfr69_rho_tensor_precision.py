"""Validated, resumable high-precision replay; no continuation-column construction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_four_storage import save_json
from scripts.cfr69_r_tensor_eval import RTensorEvaluator

OUT=Path('artifacts/cfr69_rho_tensor_precision_20261028')
RHO=Path('artifacts/cfr69_rho_meta_20261026')
EXT=Path('artifacts/cfr69_rho07_extended_20261028')
S='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
B='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'

def jobs(include_optimized=False):
    result=[]
    targets=[('R06',B,Path('artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000'),
              Path('artifacts/cfr69_r_meta_20261024/evaluation_r06/optimized_early_d1/early_policy.npz'))]
    targets += [(f'rho{i:02d}',S,RHO/f'solve_rho{i:02d}/snapshot_02000',
                 RHO/f'evaluation_rho{i:02d}/optimized_early_d1/early_policy.npz') for i in range(1,9)]
    for tag,suffix,snapshot,early in targets:
        if not snapshot.exists():continue
        for mode in (('optimized','direct') if include_optimized else ('direct',)):
            if mode=='optimized' and not early.exists():continue
            result.append(dict(tag=tag,mode=mode,suffix=suffix,snapshot=str(snapshot),
                early=str(early) if mode=='optimized' else None,games=4194304 if mode=='optimized' else 1048576))
    for i in range(500,5001,500):
        result.append(dict(tag=f'rho07_ext_{i:05d}',mode='direct',suffix=S,
            snapshot=str(EXT/f'solve_rho07/snapshot_{i:05d}'),early=None,games=4194304 if i==5000 else 1048576))
    return result

def evaluate(job,tuning):
    folder=OUT/job['tag']/job['mode'];folder.mkdir(parents=True,exist_ok=True)
    identity=dict(job=job,tuning=tuning,method=RTensorEvaluator.METHOD,seed=202610289)
    hashes={}
    for path in [Path(job['suffix'])/'blobs.npz',Path(job['snapshot'])/'p2_first.npy',Path(job['snapshot'])/'p2_second_packed.npy']+([Path(job['early'])] if job['early'] else []):
        h=hashlib.sha256()
        with path.open('rb') as f:
            while block:=f.read(1024*1024):h.update(block)
        hashes[str(path)]=h.hexdigest()
    identity['hashes']=hashes
    if (folder/'identity.json').exists():assert json.loads((folder/'identity.json').read_text())==identity
    save_json(folder/'identity.json',identity)
    existing=sorted(folder.glob('scores_*.npy'))
    blocks=[np.load(p) for p in existing];done=sum(map(len,blocks))
    if done>=job['games']:return
    gpu=RTensorEvaluator(job['suffix'],job['snapshot'],early=job['early'],
        inference_rows=tuning['inference_rows'],parent_chunk=tuning['parent_chunk'])
    # Independent scalar parity on the historical reference and final extended policy too.
    if job['tag']=='R06' or job['tag']=='rho07_ext_05000':
        from scripts.benchmark_cfr69_r_tensor_eval import parity
        early=None
        if job['early']:
            with np.load(job['early']) as f:early={k:f[k] for k in ('opening','response')}
        save_json(folder/'parity.json',parity(gpu,early))
    start=time.perf_counter();initial=done
    while done<job['games']:
        count=min(65536,job['games']-done)
        values=gpu.score(count,start=done,batch=tuning['batch'])
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
        path=folder/f'scores_{done:09d}.npy'
        with path.with_suffix('.tmp').open('wb') as f:np.save(f,values)
        path.with_suffix('.tmp').replace(path)
        blocks.append(values);done+=count
        all_scores=np.concatenate(blocks);mean=float(all_scores.mean());se=float(all_scores.std(ddof=1)/np.sqrt(done))
        result=dict(p2_win=mean,p2_win_ci95=[mean-1.96*se,mean+1.96*se],games=done,
            target_games=job['games'],status='complete' if done==job['games'] else 'running',
            seconds_this_session=time.perf_counter()-start,games_this_session=done-initial,**identity)
        save_json(folder/'metrics.json',result);save_json(OUT/'active.json',result)
    print(json.dumps({job['tag']:job['mode'],'win':mean,'games':done}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=int);p.add_argument('--include-optimized',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if a.job is not None:
        import faulthandler
        faulthandler.dump_traceback_later(30,repeat=True)
        manifest=json.loads((OUT/'jobs.json').read_text())
        evaluate(manifest[a.job],json.loads((OUT/'benchmark/benchmark.json').read_text())['selected']);return
    # The completed solve retains ownership until its final existing evaluations finish.
    import fcntl
    with (RHO/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert json.loads((EXT/'status.json').read_text())['status']=='complete'
        save_json(OUT/'status.json',dict(status='benchmarking',pid=__import__('os').getpid(),started=time.time()))
        try:
            benchmark=OUT/'benchmark/benchmark.json'
            if not benchmark.exists() or 'selected' not in json.loads(benchmark.read_text()):
                subprocess.run([sys.executable,'-u','scripts/benchmark_cfr69_r_tensor_eval.py','--suffix',S,
                    '--snapshot',str(RHO/'solve_rho07/snapshot_02000'),
                    '--out',str(OUT/'benchmark')],check=True)
            tasks=jobs(a.include_optimized);save_json(OUT/'jobs.json',tasks)
            for i,job in enumerate(tasks):
                save_json(OUT/'status.json',dict(status='evaluating',job=i,total=len(tasks),current=job,updated=time.time()))
                subprocess.run([sys.executable,'-u',__file__,'--job',str(i)],check=True)
            save_json(OUT/'status.json',dict(status='complete',jobs=len(tasks),updated=time.time()))
        except BaseException as e:
            save_json(OUT/'status.json',dict(status='failed',error=str(e),updated=time.time()));raise

if __name__=='__main__':main()
