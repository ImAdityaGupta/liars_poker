"""Run M10/mu11 precision replays after the existing rho precision queue."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.cfr69_four_storage import save_json

OUT=Path('artifacts/cfr69_m_tensor_precision_20261028')
RHO=Path('artifacts/cfr69_rho_meta_20261026')
PREVIOUS=Path('artifacts/cfr69_rho_tensor_precision_20261028')
GAMES=4194304
JOBS=[dict(tag='M10+B',root='artifacts/cfr69_mu_meta_20261026/release_comparison/m10_config',
           snapshot='artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000',
           early='artifacts/cfr69_mu_meta_20261026/release_comparison/m10_first.npy'),
      dict(tag='Mu11+S1',root='artifacts/cfr69_mu_meta_20261026',
           snapshot='artifacts/cfr69_mu_meta_20261026/solve_mu11/snapshot_04000',
           early='artifacts/cfr69_mu_meta_20261026/evaluation_mu11/optimized_early_d1/p2_first_optimized.npy')]

def inputs(job):
    frozen=Path(job['root'])/'frozen_s.json'
    suffix=Path(json.loads(frozen.read_text())['suffix'])
    paths=[frozen,suffix/'metadata.json',suffix/'blobs.npz',Path(job['early'])]
    paths += [Path(job['snapshot'])/n for n in ('complete.json','opening.npy','response.npy')]
    for p in paths:assert p.is_file(),p
    assert np.load(job['early'],mmap_mode='r').shape==(69,126)
    return suffix,paths

def evaluate(job):
    import torch
    from scripts.cfr69_m_tensor_eval import MTensorEvaluator,validate
    torch.set_num_threads(1)
    folder=OUT/job['tag'];folder.mkdir(parents=True,exist_ok=True)
    suffix,paths=inputs(job);hashes={}
    for p in paths:
        h=hashlib.sha256()
        with p.open('rb') as f:
            while chunk:=f.read(1024*1024):h.update(chunk)
        hashes[str(p)]=h.hexdigest()
    identity=dict(job=job,hashes=hashes,method=MTensorEvaluator.METHOD,seed=202610289,games=GAMES)
    if (folder/'identity.json').exists():assert json.loads((folder/'identity.json').read_text())==identity
    save_json(folder/'identity.json',identity)
    blocks=[np.load(p) for p in sorted(folder.glob('scores_*.npy'))];done=sum(map(len,blocks))
    if done==GAMES:return
    save_json(OUT/'active.json',dict(tag=job['tag'],stage='loading',games=done,target_games=GAMES))
    gpu=MTensorEvaluator(str(suffix),job['snapshot'],job['early'])
    save_json(OUT/'active.json',dict(tag=job['tag'],stage='validating',games=done,target_games=GAMES))
    validation=validate(gpu);save_json(folder/'validation.json',validation)
    print(json.dumps(dict(tag=job['tag'],validation=validation)),flush=True)
    sweep=[]
    for batch in (8192,32768,65536):
        gpu.choice_cache.clear();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        try:
            gpu.score(65536,seed=731,batch=batch)
            gpu.score(65536,seed=731,start=65536,batch=batch)
            torch.cuda.synchronize()
            sweep.append(dict(batch=batch,seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))
        except torch.cuda.OutOfMemoryError:
            sweep.append(dict(batch=batch,status='oom'))
        save_json(folder/'batch_sweep.json',sweep)
    batch=min((r for r in sweep if 'seconds' in r),key=lambda r:r['seconds'])['batch']
    start=time.perf_counter();initial=done
    while done<GAMES:
        count=min(65536,GAMES-done);values=gpu.score(count,start=done,batch=batch)
        path=folder/f'scores_{done:09d}.npy'
        with path.with_suffix('.tmp').open('wb') as f:np.save(f,values)
        path.with_suffix('.tmp').replace(path);blocks.append(values);done+=count
        x=np.concatenate(blocks);mean=float(x.mean());half=float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
        result=dict(tag=job['tag'],status='complete' if done==GAMES else 'running',stage='scoring',
                    games=done,target_games=GAMES,p1_win=mean,p1_win_ci95=[mean-half,mean+half],
                    seconds_this_session=time.perf_counter()-start,games_this_session=done-initial,
                    batch=batch,seed=202610289,method=MTensorEvaluator.METHOD)
        save_json(folder/'metrics.json',result);save_json(OUT/'active.json',result)
    print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=int);p.add_argument('--check',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.job is not None:evaluate(JOBS[a.job]);return
    for job in JOBS:inputs(job)
    if a.check:print('Both saved policies and attackers verified');return
    with (OUT/'runner.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save_json(OUT/'jobs.json',JOBS)
        save_json(OUT/'status.json',dict(status='waiting',after=str(PREVIOUS),jobs=2,games_each=GAMES,pid=os.getpid()))
        # Do not consume the GPU or overtake the existing queue.
        while json.loads((PREVIOUS/'status.json').read_text()).get('status')!='complete':time.sleep(15)
        with (RHO/'runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                for i,job in enumerate(JOBS):
                    save_json(OUT/'status.json',dict(status='evaluating',job=i,total=2,current=job,updated=time.time()))
                    subprocess.run([sys.executable,'-u',__file__,'--job',str(i)],env=env,check=True)
                x,y=[np.concatenate([np.load(p) for p in sorted((OUT/j['tag']).glob('scores_*.npy'))]) for j in JOBS]
                delta=y-x;mean=float(delta.mean());half=float(1.96*delta.std(ddof=1)/np.sqrt(len(delta)))
                save_json(OUT/'paired_comparison.json',dict(mu11_minus_m10=mean,ci95=[mean-half,mean+half],games=len(delta),
                    note='Matched counter streams; each target faces its own saved optimized-start attacker.'))
                save_json(OUT/'status.json',dict(status='complete',jobs=2,updated=time.time()))
            except BaseException as e:
                save_json(OUT/'status.json',dict(status='failed',error=repr(e),updated=time.time()));raise

if __name__=='__main__':main()
