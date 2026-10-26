"""Sequential, bounded 5090 screen; preserve the source checkpoint and every result."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from liars_poker.training.average_policy_refit import atomic_json, append_jsonl, utc

ARMS=[('control',[]),('roots30',['--root-ratio','30']),('roots10',['--root-ratio','10']),
      ('regret16k',['--regret-batch','16384']),('regret_lr1e4',['--regret-lr','0.0001']),
      ('edges16m',['--edge-target','16000000'])]


def run_stage(root,name,command):
    complete=root/'stages'/f'{name}.json'
    if complete.exists() and json.loads(complete.read_text()).get('status')=='complete':return
    if (root/'PAUSE').exists():raise InterruptedError('Screen PAUSE requested')
    if shutil.disk_usage(root).free<2*1024**3:raise OSError('Screen requires 2 GiB free; no files deleted')
    started=time.time();command=list(map(str,command))
    with (root/f'{name}.log').open('a') as log:
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        append_jsonl(root/'events.jsonl',dict(stage=name,event='started',pid=p.pid,command=command,utc=utc()))
        while p.poll() is None:
            atomic_json(root/'status.json',dict(status='running',stage=name,child_pid=p.pid,seconds=time.time()-started,utc=utc()))
            time.sleep(10)
        if p.returncode:
            raise RuntimeError(f'{name} exited {p.returncode}; see {root/name}.log')
    result=dict(stage=name,status='complete',seconds=time.time()-started,utc=utc())
    atomic_json(complete,result);append_jsonl(root/'events.jsonl',result)
    atomic_json(root/'review.json',dict(status='review_requested',stage=name,utc=utc(),
        instruction='Inspect results and decide whether any promising arm deserves extension. Queue is bounded.'))


def main(a):
    root=a.root;root.mkdir(parents=True,exist_ok=True);(root/'stages').mkdir(exist_ok=True)
    source=root/'source_checkpoint.pt.zst'
    if not source.is_file():raise FileNotFoundError(source)
    sha=hashlib.sha256()
    with source.open('rb') as f:
        for data in iter(lambda:f.read(8*1024**2),b''):sha.update(data)
    atomic_json(root/'manifest.json',dict(source=str(source),source_sha256=sha.hexdigest(),arms=ARMS,
        updates=250,games=65536,pid=os.getpid(),created_utc=utc(),
        checkpoints='Immutable source; short arms preserve policies and logs, not separate replay checkpoints'))
    run_stage(root,'average',[sys.executable,'-u','scripts/screen_cfr69_hybrid_average.py',
                             '--checkpoint',source,'--out',root/'average'])
    parent=Path('artifacts/cfr69_hybrid_p2_20261026')
    for name,settings in ARMS:
        run=root/'arms'/name;run.mkdir(parents=True,exist_ok=True)
        baseline=run/'evaluations/baseline'
        if not baseline.exists():shutil.copytree(parent/'evaluations/baseline',baseline)
        command=[sys.executable,'-u','scripts/run_cfr69_neural_suffix.py','--run',run,
            '--prefix-mode','p1','--hybrid-p2','--b','artifacts/cfr69_opening_rollout_bench_20261020/base_policy',
            '--j','artifacts/cfr69_opening_rollout_bench_20261020/j_policy',
            '--m','artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000',
            '--r','artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000',
            '--batch','32768','--p2-batch','2048','--batch-ceilings','131072','4096',
            '--eval-games','65536','--eval-batch','4096','--fork-from',source,
            '--fork-updates','250','--screen-policy-only',*settings]
        run_stage(root,name,command)
        status=json.loads((run/'status.json').read_text())
        if status.get('status')!='complete':raise InterruptedError(f'{name} stopped before completion')
    run_stage(root,'comparisons',[sys.executable,'-u','scripts/evaluate_cfr69_hybrid_screen.py','--root',root])
    atomic_json(root/'status.json',dict(status='complete_review_required',utc=utc()))
    atomic_json(root/'review.json',dict(status='review_requested',stage='screen_complete',utc=utc(),
        instruction='Compare paired fresh-D1 changes, fixed opponents and timings. Confirm candidates on independent deals before extending.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CFR69_FORK_TMPDIR='/dev/shm')
    try:main(a)
    except BaseException as e:
        atomic_json(a.root/'status.json',dict(status='paused' if isinstance(e,InterruptedError) else 'failed',error=repr(e),utc=utc()))
        atomic_json(a.root/'review.json',dict(status='review_requested',error=repr(e),utc=utc()));raise
