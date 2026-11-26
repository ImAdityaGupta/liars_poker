"""Bounded Nov10 exact-leaf score plus supplied-range compact-game pilot.

Reuses the validated actual-policy D1 scorer, cached openings and controls.
Always resumes the temporarily suspended precision queue on completion/error.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from scripts import control_pbs_leaf_study as control


def launch():
    control.OUT.mkdir(parents=True, exist_ok=True)
    with (control.OUT/'worker.log').open('a') as log:
        p = subprocess.Popen([sys.executable, '-u', __file__], stdout=log, stderr=log,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    # Child registers itself after interpreter exec, avoiding command-line races.
    print(json.dumps(dict(pid=p.pid, log=str(control.OUT/'worker.log'))), flush=True)


def main():
    control.atomic(control.OUT/'job.json', dict(identity=control.identity(os.getpid()), utc=control.utc()))
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts import run_pbs_opening_idea_study as study
    from scripts.pbs_last_claim_game import LastClaimGame
    from scripts.pbs_last_claim_range import RangeLastClaimGame
    from scripts.run_pbs_last_claim_learning import Learner
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    from scripts.run_pbs_sog import save

    study.STUDY = control.OUT
    event = study.event
    previous = json.loads((control.OUT/'pause.json').read_text())['dashboard']
    control.atomic(control.LAB/'dashboard_active.json', dict(previous, phase='studies',
        study=control.OUT.name, pause_kind='in_memory',
        study_description='Frozen November 10 exact continuation + range-conditioned compact-game pilot. Existing precision scoring is paused and will resume automatically.'))
    event(stage='initializing', description='Exact November 10 continuation; no learning. Four bounded range-conditioned pilot solves.')
    d, t, c = setup()
    from tests.test_pbs_sog import toy
    td, tt, _, _ = toy()
    cpu = RangeLastClaimGame(td, tt, td, last=0, actor=1)
    gpu = RangeLastClaimGame(td.float().cuda(), tt.float().cuda(), td.float().cuda(), last=0, actor=1)
    cp = Learner(cpu, 'rm', 1.); gp = Learner(gpu, 'rm', 1.)
    with torch.no_grad():
        for _ in range(16): cp.step(); gp.step()
    torch.testing.assert_close(gp.p.cpu().double(), cp.p, rtol=1e-4, atol=3e-5)
    event(stage='cpu_cuda_parity_passed', updates=16, max_error=float((gp.p.cpu().double()-cp.p).abs().max()))
    del cp, gp, cpu, gpu
    source = ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt'
    original = torch.load(source, map_location=d.device, weights_only=False)
    game = LastClaimGame(d, t)
    p = original['policy']
    assert p.shape == (game.k+1, game.h, game.k+1)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]), rtol=2e-5, atol=2e-6)
    assert p.min() >= 0 and (p * ~game.legal[:, None]).abs().max() == 0
    start = time.perf_counter()
    with torch.no_grad():
        values = game.evaluate(p[None].expand(2, -1, -1, -1))
        torch.cuda.synchronize()
    backup_seconds = time.perf_counter() - start
    weighted_error = float((values*d - original['payoff']).abs().max())
    # Saved payoff is already chance weighted; compare rather than weight twice.
    torch.testing.assert_close(values*d, original['payoff'], rtol=3e-5, atol=2e-8)
    torch.testing.assert_close(values[0], -values[1].transpose(-1, -2), rtol=3e-5, atol=3e-6)
    assert values.abs().max() < 1.00003
    template = ChoiceMatrixValue(d, t)
    correction = torch.where(d[None] > 0, values[0, 1:] - template.call_utility, 0.)
    target = control.OUT/'nov10_exact.pt'
    save(target, dict(arch='matrix_choice', model={'correction': correction.cpu()},
        construction='Exact unweighted continuation of frozen, seat-shared November 10 policy, including its CALL action',
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        backup_seconds=backup_seconds, weighted_error=weighted_error))
    checks = dict(backup_seconds=backup_seconds, weighted_error=weighted_error,
                  policy_entries=p.numel(), payoff_entries=correction.numel(), model_bytes=target.stat().st_size,
                  original_description=original.get('description'), original_updates=original.get('updates'))
    control.atomic(control.OUT/'checks.json', checks)
    event(stage='exact_backup_verified', **checks)
    del original, values, template, correction, p, game
    gc.collect(); torch.cuda.empty_cache()

    # Bounded feasibility probe: same frozen policy space, different supplied
    # beliefs. These are synthetic diagnostic beliefs, not claimed on-policy PBSs.
    summaries = []
    with torch.no_grad():
        for last, actor in ((24, 0), (48, 1)):
            saved_policies = []
            for tilted in (False, True):
                name = f'last{last}_actor{actor}_tilt{int(tilted)}'
                joint = d.clone()
                if tilted:
                    joint *= (.6*c[:, 0]).exp()[:, None] * (1.1*c[:, -1]).exp()[None, :]
                g = RangeLastClaimGame(d, t, joint, last=last, actor=actor)
                learner = Learner(g, 'rm', 1.)
                began = time.perf_counter(); learner.compile(); torch.cuda.synchronize()
                compile_seconds = time.perf_counter()-began
                event(stage='range_compile', candidate=name, seconds=compile_seconds)
                curve = []; count = 0; solve_seconds = 0.
                for updates in (128, 512, 2048):
                    tic = time.perf_counter()
                    for _ in range(updates-count): learner.graph.replay()
                    torch.cuda.synchronize(); solve_seconds += time.perf_counter()-tic; count=updates
                    average = learner.average()
                    row = dict(updates=updates, seconds=solve_seconds,
                        current=g.diagnostics(learner.p), average=g.diagnostics(average))
                    assert abs(row['average']['terminal_probability']-1)<1e-4
                    assert row['average']['probability_error']<1e-5
                    curve.append(row); event(stage='range_checkpoint', candidate=name, **row)
                vals = g.evaluate(average)
                record = dict(name=name,last=last,actor=actor,tilted=tilted,compile_seconds=compile_seconds,
                              solve_seconds=solve_seconds,curve=curve)
                save(control.OUT/f'{name}.pt', dict(policy=average.cpu(), initial_joint=g.initial_joint.cpu(),
                    root_payoffs=vals[:, last+1].cpu(), record=record))
                saved_policies.append(average.cpu()); summaries.append(record)
                del learner, average, vals, g
                gc.collect(); torch.cuda.empty_cache()
            change = float((saved_policies[1][actor,last+1]-saved_policies[0][actor,last+1]).abs().sum(-1).mean()/2)
            summaries[-1]['root_policy_mean_TV_vs_untilted'] = change
            event(stage='range_pair_complete', last=last, actor=actor, root_mean_TV=change)
    control.atomic(control.OUT/'range_results.json', summaries)

    args = SimpleNamespace(name='nov10_exact', source=str(target.relative_to(control.LAB)),
                           depth=2, extra=4096, updates=4096, games=128, seed=2026112223, bytes_per_edge=0)
    out = control.OUT/args.name; out.mkdir(exist_ok=True)
    net = study.load(args,d,t,c)
    study.gate(d,t,c,net)
    study.opening(args,d,t,c,net,out)
    study.clean()
    study.score(args,d,t,c,net,out)
    event(stage='complete', description='Frozen Nov10 leaf and supplied-range pilots finished; resuming saved precision queue.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    if args.launch:
        launch()
    else:
        try:
            main()
        except BaseException:
            control.atomic(control.OUT/'failure.json',dict(utc=control.utc(),error=traceback.format_exc()))
            raise
        finally:
            control.resume()
