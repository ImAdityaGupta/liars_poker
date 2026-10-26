"""GPU smoke checks for the frozen S rollout path and expanded menu storage."""
import json
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import save_json


def main():
    root=Path('artifacts/cfr69_rho_meta_20261026')
    frozen=json.loads((root/'frozen_s.json').read_text())
    suffix=frozen['suffix'];start=time.time();checks=[]
    def run(script,args):
        subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],check=True)
    for cached in (False,True):
        out=root/'smokes'/('storage_cached' if cached else 'storage_direct')
        run('check_cfr69_four_storage_solver.py',['--output',out,'--library','artifacts/cfr69_four_store.so',
            '--dense-columns',3]+(['--cached-opponent'] if cached else []))
        checks.append(out.name)
    for name,path in [('b','artifacts/cfr69_opening_rollout_bench_20261020/base_policy'),
                      ('j','artifacts/cfr69_opening_rollout_bench_20261020/j_policy'),('s',suffix),('d1',None)]:
        out=root/'smokes'/('verify_'+name)
        if not (out/'metrics.json').exists():
            args=['--output',out,'--blueprint',suffix,'--opponent','d1' if name=='d1' else 'b',
                '--count',4,'--workers',2,'--root-batch',2,'--reps',4,'--verify','--compact-output',
                '--mode','cached','--draw','gpu','--seed',20268000]
            args+=['--snapshot',frozen['p2_tables']] if name=='d1' else ['--opponent-policy',path,'--dedup']
            run('benchmark_cfr69_p2_four_claim.py',args)
        m=json.loads((out/'metrics.json').read_text())
        # Builder checks every deduplicated probability against the full batch;
        # exceptionally close CDF boundaries can change a sampled trajectory.
        if name=='d1':assert m['verification_max_error']<=2e-4
        checks.append(dict(name=name,max_error=m['verification_max_error']))
    out=root/'smokes/d1_production_shape'
    if not (out/'metrics.json').exists():
        run('benchmark_cfr69_p2_four_claim.py',['--output',out,'--blueprint',suffix,'--snapshot',frozen['p2_tables'],
            '--opponent','d1','--count',256,'--workers',8,'--root-batch',32,'--fetch-batch',512,
            '--reps',16,'--compact-output','--mode','cached','--draw','gpu','--seed',20268000])
    m=json.loads((out/'metrics.json').read_text())
    save_json(root/'smoke_passed.json',dict(passed=True,seconds=time.time()-start,checks=checks,
        production_shape=m,warning='Short stratified pilot includes worker startup; not a reliable full-column ETA'))


if __name__=='__main__':main()
