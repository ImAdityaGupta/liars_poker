"""Bounded per-machine tuning followed by rho confirmation and mu checks."""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import save_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['3090','6000d','5090','5090-value'],required=True)
    ap.add_argument('--hourly',type=float,required=True);ap.add_argument('--budget-seconds',type=int,default=900)
    a=ap.parse_args();root=Path('artifacts/cfr69_machine_benchmark');root.mkdir(parents=True,exist_ok=True)
    suffix='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
    seed='artifacts/cfr69_rho_meta_20261026/seed_s';start=time.monotonic();records=[]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0')
    def run(name,script,args,timeout=150):
        save_json(root/'status.json',dict(status='running',stage=name,seconds=time.monotonic()-start,records=records))
        t=time.monotonic()
        try:
            with (root/(name+'.log')).open('w') as log:
                p=subprocess.Popen([sys.executable,'-u','scripts/'+script,*map(str,args)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                    raise
            if p.returncode:raise RuntimeError(f'Exit {p.returncode}')
            return time.monotonic()-t
        except Exception as exc:
            raise RuntimeError(f'{name}: {exc}') from exc
    def column(name,w,rb=32,fetch=512,count=1024,opponent='d1',index_start=None,mu=False):
        out=root/name;cmd=['--output',out,'--blueprint',suffix,'--snapshot',seed,'--opponent',opponent,
            '--count',count,'--workers',w,'--root-batch',rb,'--fetch-batch',fetch,'--reps',16,
            '--mode','cached','--draw','gpu','--seed',20268000]
        if mu:cmd+=['--defender-seat',0,'--snapshot',str(Path(suffix).parent)]
        else:cmd+=['--compact-output']
        if opponent!='d1':cmd+=['--opponent-policy','artifacts/cfr69_opening_rollout_bench_20261020/base_policy','--dedup']
        if index_start is not None:cmd+=['--index-start',index_start]
        try:
            wall=run(name,'benchmark_cfr69_p2_four_claim.py',cmd,timeout=180)
            m=json.loads((out/'metrics.json').read_text())
            worker=[json.loads(p.read_text()) for p in out.glob('worker_*.json')]
            steady=max(x['wall_seconds']-x['initialization_seconds'] for x in worker)
            r=dict(name=name,workers=w,root_batch=rb,fetch=fetch,count=count,opponent=opponent,
                wall=wall,builder_wall=m['wall_seconds'],steady_seconds=steady,
                steady_roots_s=count/steady,wall_roots_s=count/wall,
                compute_dollars_full=m['full_column_hours']*a.hourly,
                active_pair_fraction=m['active_pair_fraction'],peak_rss_gb=m['peak_worker_rss_gb'],
                peak_vram_gb=max(x['peak_cuda_reserved_bytes'] for x in worker)/2**30)
        except Exception as exc:r=dict(name=name,error=str(exc),workers=w,root_batch=rb,fetch=fetch)
        records.append(r);save_json(root/'records.json',records);print(json.dumps(r),flush=True)
        return r
    try:
        run('mu_checks','check_cfr69_mu_port.py',[],timeout=120)
        for w in ([4,8] if a.kind=='5090-value' else [2,4,8,12] if a.kind=='3090' else [4,8,16] if a.kind=='5090' else [4,8,16,24]):
            r=column(f'd1_w{w}',w)
            if 'error' in r:break
        good=[r for r in records if 'error' not in r]
        if not good:raise RuntimeError('No worker configuration succeeded')
        best=max(good,key=lambda r:r['steady_roots_s']);w=best['workers']
        for rb in (() if a.kind=='5090-value' else (16,64) if a.kind=='5090' else (16,64,128)):
            if time.monotonic()-start>a.budget_seconds*.55:break
            column(f'd1_w{w}_r{rb}',w,rb)
        good=[r for r in records if 'error' not in r];best=max(good,key=lambda r:r['steady_roots_s'])
        for fetch in (() if a.kind=='5090-value' else (1024,) if a.kind=='5090' else (256,1024)):
            if time.monotonic()-start>a.budget_seconds*.65:break
            column(f'd1_w{best["workers"]}_r{best["root_batch"]}_f{fetch}',best['workers'],best['root_batch'],fetch)
        best=max([r for r in records if 'error' not in r],key=lambda r:r['steady_roots_s'])
        w,rb,fetch=best['workers'],best['root_batch'],best['fetch']
        confirm_count=2048 if a.kind=='5090-value' else 4096
        confirmation=column('d1_confirmation',w,rb,fetch,count=confirm_count)
        matched=column('d1_production_window',w,rb,fetch,count=confirm_count,index_start=65536)
        fixed=[]
        for fw in ([] if a.kind.startswith('5090') else sorted(set((2,w)))):
            if time.monotonic()-start>a.budget_seconds:break
            fixed.append(column(f'fixed_w{fw}',fw,rb,fetch,count=512,opponent='b'))
        mu=None if a.kind.startswith('5090') else column('mu_confirmation',w,rb,fetch,count=256,mu=True)
        evaluations=[]
        for batch in (() if a.kind.startswith('5090') else (512,2048,8192)):
            if time.monotonic()-start>a.budget_seconds+120:break
            out=root/f'eval_{batch}'
            wall=run(f'eval_{batch}','evaluate_cfr69_r.py',['--blueprint',suffix,'--snapshot',seed,
                '--j-policy','artifacts/cfr69_opening_rollout_bench_20261020/j_policy',
                '--m02','unused','--latest-m','unused','--only','D1','--games',16384,'--batch',batch,
                '--seed',20269000,'--output',out])
            evaluations.append(dict(batch=batch,wall=wall,metrics=json.loads((out/'metrics.json').read_text())))
        save_json(root/'complete.json',dict(kind=a.kind,hourly=a.hourly,seconds=time.monotonic()-start,
            tuned=best,confirmation=confirmation,matched=matched,fixed=fixed,mu=mu,evaluations=evaluations))
        save_json(root/'status.json',dict(status='complete',seconds=time.monotonic()-start,records=records))
    except BaseException as exc:
        save_json(root/'status.json',dict(status='failed',error=str(exc),records=records));raise


if __name__=='__main__':main()
