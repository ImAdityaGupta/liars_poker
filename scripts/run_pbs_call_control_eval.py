"""Finite, no-learning AIVAT-style precision check for fixed CALL-leaf policies.

Calibrate on independent trajectories, freeze one scalar coefficient per seat,
then replay the saved comparison with auxiliary hybrid rollout controls. Actual
play and its private CFR draws use their original RNG; auxiliary rollouts use
a separate generator. No corrected score is clipped or counted as extra data.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import gc
import hashlib
import json
import subprocess
import sys
import time
import traceback
import tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_call_depth import CallDepthSearch
from scripts.pbs_simple_leaf_search import SimpleLeafSearch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs_match_controls import fit_coefficients
from scripts.run_pbs_call_depth_eval import summary
from scripts.run_pbs30 import atomic_json


def corrected(record, coefficients, column=-1):
    y = np.asarray(record['scores'], dtype=np.float64)
    z = np.asarray(record['controls'], dtype=np.float64)[:, :, column]
    return y + np.asarray(coefficients)[:, None] * z


def assessment(record, coefficients):
    raw = np.asarray(record['scores']); adjusted = corrected(record, coefficients)
    raw_var = raw.var(1, ddof=1); var = adjusted.var(1, ddof=1)
    return dict(raw=summary(raw), primary_calibrated_4096=summary(adjusted),
                unit_4096=summary(corrected(record, [1., 1.])),
                calibrated_1024=summary(corrected(record, coefficients, 0)),
                variance_reduction_per_seat=(raw_var / var).tolist(),
                balanced_variance_reduction=float(raw_var.sum() / var.sum()),
                coefficients=coefficients,
                control_means=np.asarray(record['controls']).mean(1).tolist(),
                seconds=record.get('seconds'),
                control_seconds=record.get('control_seconds'))


def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    def log(**kw):
        event = dict(**kw, elapsed=time.perf_counter()-started,
                     utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        atomic_json(out/'status.json', event)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    if (out/'failed.json').exists():
        (out/'failed.json').rename(out/f'prior_failure_{int(time.time())}.json')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    d, t, c = game55('cuda')
    opponent = Opponent55(path=a.opponent); opponent.tag = 'hybrid152k'
    manifest = dict(args=vars(a), calibration_seed=15150401,
                    confirmation_seed=141949, rollout_counts=[1024, 4096],
                    primary='4096-rollout control; one pilot-fitted coefficient per seat, clipped to [0,2]',
                    sampling='pre-update linear private iterate; phase-zero average belief handoff',
                    metric='fixed-opponent wins, not exploitability',
                    reused_confirmation_seed=True, coefficients_fitted_on_confirmation=False,
                    policy_changes=False,
                    source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for p in [__file__, 'scripts/pbs69_claim_order_eval.py',
                                  'scripts/pbs_hybrid_rollout_controls.py', 'scripts/pbs_call_depth.py']})
    atomic_json(out/'manifest.json', manifest)
    def search(depth):
        if depth == 4: return CallDepthSearch(d, t, depth=4)
        return SimpleLeafSearch(d, t, HalfCallValue(d,t,c).eval(), mode='call',
                                batches=(16,32,64), adaptive=True)
    # Full 69-claim GPU parity: enabling scoring controls must not change play.
    if not (out/'gpu_gate.json').exists():
        checks = []
        for depth in (2,4):
            log(kind='gpu_gate_start', depth=depth)
            engine = search(depth)
            plain = evaluate_claim_order(engine, opponent, 4, lambda **kw:None,
                                         updates=8, seed=151599, controls=False)
            engine.clear(); del engine; gc.collect(); torch.cuda.empty_cache()
            engine = search(depth)
            provider = HybridRolloutControls(opponent,t,counts=(16,64),seed=151598,
                                              action_chunk=256,inference_rows=65536)
            checked = evaluate_claim_order(engine, opponent, 4, lambda **kw:None,
                                           updates=8, seed=151599, control_provider=provider)
            difference = float(np.max(np.abs(np.asarray(plain['scores'])-checked['scores'])))
            assert difference < 1e-8, (depth, difference)
            checks.append(dict(depth=depth, max_raw_difference=difference,
                               control_stats=provider.stats()))
            engine.clear(); del engine, provider; gc.collect(); torch.cuda.empty_cache()
        atomic_json(out/'gpu_gate.json', dict(passed=True, checks=checks))
        log(kind='gpu_gate_passed', checks=checks)
    all_results = {}; confirmed = {}
    for depth in (2,4):
        coef_path = out/f'coefficients_depth{depth}.json'
        for stage, games, seed in [('pilot', a.pilot,15150401),('confirmation',a.games,141949)]:
            path = out/f'{stage}_depth{depth}.json'
            if path.exists():
                record = json.loads(path.read_text())
                assert record['games_per_seat']==games and record['seed']==seed
            else:
                engine = search(depth)
                provider = HybridRolloutControls(opponent,t,counts=(1024,4096),
                    seed=seed+400000003+depth*100003, action_chunk=32,inference_rows=65536)
                log(kind='pool_start',stage=stage,depth=depth,games_per_seat=games)
                def progress(**kw):
                    kw.setdefault('depth',depth)
                    kw.setdefault('stage',stage)
                    log(**kw)
                def partial(r):
                    atomic_json(out/f'partial_{stage}_depth{depth}.json',r)
                    item = dict(kind='cohort_complete',stage=stage,depth=depth,
                                completed_per_seat=r['completed_per_seat'])
                    if stage=='confirmation':
                        co = json.loads(coef_path.read_text())['coefficients']
                        item['comparison']=assessment(r,co)
                    log(**item)
                record = evaluate_claim_order(engine,opponent,games,progress,
                    updates=a.updates,seed=seed,control_provider=provider,
                    cohort_size=a.cohort,cohort_callback=partial)
                atomic_json(path,record)
                engine.clear(); del engine, provider; gc.collect(); torch.cuda.empty_cache()
            if stage=='pilot':
                co = [float(np.clip(fit_coefficients(record['scores'][s],
                      np.asarray(record['controls'][s])[:,-1:])[0],0,2)) for s in (0,1)]
                atomic_json(coef_path,dict(coefficients=co,calibration_seed=seed,
                    games_per_seat=games,method='single 4096-rollout control per seat'))
                log(kind='coefficients_frozen',depth=depth,coefficients=co,pilot=assessment(record,co))
            else:
                co = json.loads(coef_path.read_text())['coefficients']
                oldpath = Path(a.reference)/f'games_depth{depth}.json'
                previous = json.loads(oldpath.read_text())
                assert previous['seed']==seed and previous['updates']==a.updates
                count = min(games, previous['games_per_seat'])
                difference = float(np.max(np.abs(np.asarray(previous['scores'])[:,:count]
                                    -np.asarray(record['scores'])[:,:count])))
                if difference >= 2e-5:
                    # Different cohort sizes choose different numerical batch
                    # shapes in the old two-ply engine. Accept only after BOTH
                    # controlled/uncontrolled parity and a historical-cohort
                    # replay have isolated this independently from controls.
                    parity=json.loads((out/'replay_parity.json').read_text())
                    assert depth==2 and parity['64']['max_difference']<1e-8 and parity['256']['max_difference']<2e-5, (depth,difference,parity)
                    log(kind='historical_batch_difference_verified',depth=depth,
                        max_trajectory_difference=difference,parity=parity)
                result = assessment(record,co)
                result.update(saved_score_max_difference=difference,checked_previous_per_seat=count)
                all_results[f'depth{depth}'] = result
                confirmed[depth] = corrected(record,co)
                atomic_json(out/'results.json',all_results)
                log(kind='confirmation_complete',depth=depth,result=result)
    all_results['paired_depth4_minus_depth2'] = summary(confirmed[4]-confirmed[2])
    all_results['note'] = ('Confirmation replays the previously sampled 256/seat games; '
                          'it is not additional independent evidence. Calibration is independent. '
                          'The two-ply cohort differs from its historical run; see numerical replay checks. '
                          'Control baselines affect scoring only; no new training or intended policy changes.')
    atomic_json(out/'results.json',all_results)
    subprocess.run([sys.executable,'scripts/analyze_pbs_call_controls.py','--out',str(out),'--plot'],check=True)
    archive=out.parent/f'{out.name}_results.tar.gz'
    with tarfile.open(archive,'w:gz') as f:f.add(out,arcname=str(out))
    atomic_json(out/'archive_receipt.json',dict(path=str(archive),bytes=archive.stat().st_size,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    log(kind='complete',results=all_results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--games',type=int,default=256)
    p.add_argument('--pilot',type=int,default=64)
    p.add_argument('--updates',type=int,default=512)
    p.add_argument('--cohort',type=int,default=64)
    p.add_argument('--opponent',default='artifacts/reference_hybrid152k/average_policy')
    p.add_argument('--reference',default='artifacts/pbs_call_depth_eval_20261115')
    p.add_argument('--detach',action='store_true')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--detach']],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,args=vars(a)))
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit
    try: main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
