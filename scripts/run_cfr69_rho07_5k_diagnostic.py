"""Evaluation-only own-D1 column, optimized early attacker, and 4M-game replay."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import save_json

OUT=Path('artifacts/cfr69_rho07_5k_diagnostic_20261028')
RHO=Path('artifacts/cfr69_rho_meta_20261026')
SNAP=Path('artifacts/cfr69_rho07_extended_20261028/solve_rho07/snapshot_05000')
SUFFIX='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
COLUMN=OUT/'column_d1_5k'
EARLY=OUT/'optimized_early'
TAG='rho07_ext_05000'

def main():
    p=argparse.ArgumentParser();p.add_argument('--replay',action='store_true');p.add_argument('--check',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    info=json.loads((SNAP/'complete.json').read_text())
    assert info['iteration']==5000 and info['suffix_policy']==SUFFIX
    for name in ('p2_first.npy','p2_second_packed.npy'):assert (SNAP/name).is_file()
    if a.replay:
        import torch
        import scripts.run_cfr69_rho_tensor_precision as replay
        torch.set_num_threads(1);replay.OUT=OUT/'replay'
        tuning=json.loads(Path('artifacts/cfr69_rho_tensor_precision_20261028/benchmark/benchmark.json').read_text())['selected']
        replay.evaluate(dict(tag=TAG,mode='optimized',suffix=SUFFIX,snapshot=str(SNAP),
                            early=str(EARLY/'early_policy.npz'),games=4194304),tuning)
        return
    assert json.loads(Path('artifacts/cfr69_rho_tensor_precision_20261028/status.json').read_text())['status']=='complete'
    assert json.loads(Path('artifacts/cfr69_m_tensor_precision_20261028/status.json').read_text())['status']=='complete'
    assert shutil.disk_usage(OUT).free/2**30>=6,'Need 6 GiB free; no automatic deletion'
    if a.check:print('5k snapshot, frozen S suffix, completed evaluation queues and disk checks passed');return
    with (RHO/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # User stopped future meta iterations. This prevents an old launcher
        # from silently restarting them after this evaluation-only task.
        (RHO/'STOP_AFTER_STAGE').write_text('User ended rho meta iterations; evaluation-only 5k diagnostic.\n')
        state=dict(status='running',pid=os.getpid(),started=time.time(),snapshot=str(SNAP),games=4194304)
        env=dict(os.environ,PYTHON=sys.executable,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        def run(stage,cmd,progress):
            cmd=list(map(str,cmd))
            state.update(stage=stage,stage_started=time.time(),progress=str(progress),updated=time.time(),error=None)
            save_json(OUT/'status.json',state)
            with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,command=cmd,started=time.time()))+'\n')
            with (OUT/f'{stage}.log').open('a') as log:
                subprocess.run([sys.executable,'-u',*map(str,cmd)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        config=dict(snapshot=str(SNAP),suffix=SUFFIX,column_reps=16,workers=8,root_batch=32,
                    histories=864501,games=4194304,scope='Evaluation only; no menu expansion or new defender solve')
        if (OUT/'config.json').exists():assert json.loads((OUT/'config.json').read_text())==config
        save_json(OUT/'config.json',config)
        try:
            if not (COLUMN/'column/complete.json').exists():
                run('continuation_column',['scripts/benchmark_cfr69_p2_four_claim.py',
                    '--output',COLUMN,'--blueprint',SUFFIX,'--snapshot',SNAP,'--opponent','d1',
                    '--count',864501,'--workers',8,'--root-batch',32,'--fetch-batch',512,
                    '--reps',16,'--mode','cached','--draw','gpu','--compact-output','--seed',20268007],COLUMN/'progress.json')
            if not (EARLY/'optimization.json').exists():
                run('optimized_early',['scripts/optimize_cfr69_r_early.py','--blueprint',SUFFIX,
                    '--snapshot',SNAP,'--column',COLUMN/'column','--output',EARLY],EARLY/'progress.json')
            run('precision_replay',[__file__,'--replay'],OUT/'replay/active.json')
            result=json.loads((OUT/'replay'/TAG/'optimized/metrics.json').read_text())
            assert result['status']=='complete' and result['games']==4194304
            save_json(OUT/'metrics.json',result)
            state.update(status='complete',updated=time.time(),stage='complete');save_json(OUT/'status.json',state)
        except BaseException as e:
            state.update(status='failed',error=repr(e),updated=time.time());save_json(OUT/'status.json',state);raise

if __name__=='__main__':main()
