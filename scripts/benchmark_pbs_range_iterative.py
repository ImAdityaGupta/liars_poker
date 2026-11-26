"""Parity, throughput and convergence of refreshed-belief compact solves."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from scripts.control_pbs_range_iterative import OUT, atomic, identity, utc


def event(**row):
    row['utc'] = utc(); OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT/'status.json', row)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def run(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_last_claim_batched import BatchedRangeGames, BatchedRangeLearner, backward_belief_policy
    from scripts.pbs_last_claim_fast import FastRangeGames, StableRangeLearner
    d, t, c = setup()
    data = torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt', map_location=d.device, weights_only=False)
    initial = torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt', map_location=d.device, weights_only=False)['policy']
    initial = initial[None].expand(2, -1, -1, -1).contiguous()
    eligible = torch.where((data['states'] >= a.start) & (data['states'] < min(a.start+8, t.shape[-1]+1)))[0]
    ids = eligible[torch.linspace(0, len(eligible)-1, a.batch, device=d.device).long()]
    args = (data['states'][ids], torch.arange(a.batch, device=d.device) % 2, data['x'][ids], data['y'][ids])
    slow = BatchedRangeGames(d, t, a.batch, start_state=a.start, initial_policy=initial)
    fast = FastRangeGames(d, t, a.batch, start_state=a.start, initial_policy=initial, pair_tile=a.tile)
    slow.configure(*args); fast.configure(*args)
    atomic(OUT/'job.json', dict(identity=identity(os.getpid()), utc=utc()))
    with torch.no_grad():
        event(stage='validating_compact_solver', batch=a.batch, start=a.start, tile=a.tile)
        # Test stochastic policies as well as the sharply concentrated saved prior.
        errors = []
        for p in (slow.uniform(), slow.uniform()*.93 + slow.legal[None, None, :, None]*.07/slow.legal.sum(-1)[None, None, :, None, None]):
            p = p.contiguous()
            vv = slow.evaluate(p); vf = fast.evaluate(p)
            torch.testing.assert_close(vf, vv, rtol=3e-5, atol=3e-6)
            aa, bb = slow.derivatives(p, vv), fast.derivatives(p, vf)
            for i, (z, zz) in enumerate(zip(aa, bb)):
                torch.testing.assert_close(zz, z, rtol=4e-5, atol=3e-7 if i == 0 else 3e-8)
            errors.append(dict(value=float((vf-vv).abs().max()), gradient=float((aa[0]-bb[0]).abs().max()),
                               occupancy=float((aa[2]-bb[2]).abs().max())))
        ls, lf = StableRangeLearner(slow), StableRangeLearner(fast)
        for iteration in range(1 if a.quick else 8):
            ga, ma, _ = slow.derivatives(ls.p)
            gb, mb, _ = fast.derivatives(ls.p)
            qa = ga/ma[..., None].clamp_min(torch.finfo(ga.dtype).tiny)
            qb = gb/mb[..., None].clamp_min(torch.finfo(gb.dtype).tiny)
            error = (qa-qb).abs()
            assert float(error.max()) < 2e-5, 'Incorrect conditional action derivative'
            if float(error.max()) > 2e-5:
                ix = tuple(int(v) for v in torch.unravel_index(error.argmax(), error.shape))
                event(stage='conditional_gradient_audit', iteration=iteration, index=ix,
                      error=float(error[ix]), mass_reference=float(ma[ix[:-1]]), mass_fast=float(mb[ix[:-1]]),
                      q_reference=float(qa[ix]), q_fast=float(qb[ix]))
            ls.step(); lf.step()
        pa, pb = ls.average(), lf.average()
        policy_error = float((pa-pb).abs().max())
        value_error = float((slow.evaluate(pa)-fast.evaluate(pb)).abs().max())
        weighted_error = float((((slow.evaluate(pa)-fast.evaluate(pb))[slow.ids, slow.actors, slow.states]).square()*slow.joint).sum((1, 2)).mean().sqrt())
        event(stage='optimization_parity', max_policy_difference=policy_error, max_pair_value_difference=value_error,
              on_range_pair_rmse=weighted_error)
        assert weighted_error < 1e-4, 'Material optimizer disagreement on the supplied PBS'
        # Do not require identical optimizer paths in negligible-reach rows:
        # regret matching is nonsmooth there. Exact arithmetic is tested above;
        # the supplied-PBS payoff criterion is the meaningful multi-step gate.
        del ls, vv, vf, aa, bb
        tic = time.perf_counter(); lf.compile(); torch.cuda.synchronize()
        compile_seconds = time.perf_counter()-tic
        curve = []; matrices = {}; elapsed = 0.; previous = 0
        for n in a.budgets:
            tic = time.perf_counter(); lf.advance(n-previous); torch.cuda.synchronize()
            elapsed += time.perf_counter()-tic; previous = n
            p = lf.average(); v = fast.evaluate(p); grad, mass, _ = fast.derivatives(p, v)
            gain = (grad.masked_fill(~fast.legal[None, None, :, None], -torch.inf).amax(-1) - (grad*p).sum(-1)).sum(-1)
            matrices[n] = v[fast.ids, fast.actors, fast.states].cpu()
            row = dict(updates=n, seconds=elapsed, seconds_per_PBS=elapsed/a.batch,
                       one_node_gain_win_pp=(50*gain.amax(-1).mean(0)).tolist(),
                       terminal_probability_error=float(((mass[:, :, 1:]*p[:, :, 1:, :, 0]).sum((1, 2, 3))-1).abs().max()),
                       normalization_error=float((p.sum(-1)-1).abs().max()))
            curve.append(row); event(stage='compact_convergence', batch=a.batch, start=a.start, tile=a.tile, **row)
        reference = matrices[a.budgets[-1]]; weights = fast.joint.cpu()
        for row in curve:
            row['weighted_pair_RMSE_vs_final'] = float(((matrices[row['updates']]-reference).square()*weights).sum((1, 2)).mean().sqrt())
        # Single-pass predecessor, measured on the same PBSs, not a different panel.
        p, v = backward_belief_policy(slow, slow.uniform())
        grad, mass, _ = slow.derivatives(p, v)
        gain = (grad.masked_fill(~slow.legal[None, None, :, None], -torch.inf).amax(-1)-(grad*p).sum(-1)).sum(-1)
        result = dict(batch=a.batch, start=a.start, tile=a.tile, curve=curve, parity=errors,
                      compile_seconds=compile_seconds, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                      optimizer_policy_error=policy_error, optimizer_value_error=value_error,
                      predecessor_one_node_gain_win_pp=(50*gain.amax(-1).mean(0)).tolist())
        atomic(OUT/f'probe_s{a.start}_b{a.batch}_t{a.tile}.json', result)
        event(stage='compact_probe_complete', **result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--start', type=int, default=8)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--tile', type=int, default=32)
    p.add_argument('--budgets', type=int, nargs='+', default=[16, 32, 64, 128, 256])
    p.add_argument('--quick', action='store_true')
    run(p.parse_args())
