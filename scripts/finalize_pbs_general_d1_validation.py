"""Validate fixed-batch legacy queries and restrict tuning to accepted cases.

This changes scheduling metadata only, before the A011 target begins. The raw
timing sweep is retained, including the fast but numerically drifting cases.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, json, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup, rows
from scripts.pbs_matrix_extension import prepare_legacy, make_agent
from scripts.pbs_general_block_response import observe_uniform, clear
from scripts.run_pbs30 import atomic_json

OUT = Path('artifacts/pbs_own_d1_20261119')


@torch.no_grad()
def check():
    d, t, c = setup(); prepare_legacy(); checks = []; timings = []
    agent = make_agent('A011', d, t, c, {})
    for requested in (35, 50):
        last, x, y = rows(requested, 1, d.device)
        first = observe_uniform(agent, last, 0, x, y, torch.tensor([247]))
        many = observe_uniform(agent, last, 0, x, y, torch.tensor([17, 247, 400]))
        err = dict(moment=float((first.mean-many.mean).abs().max()),
                   sampled=float((first.sampled[0]-many.sampled[1]).abs().max()),
                   belief=float((first.belief[0]-many.belief[1]).abs().max()))
        assert max(err.values()) < 2e-6, ('Observer schedule changed policy', last, err)
        # Also compare the independent deployment API at the same dimensions.
        actual = agent.solve(last, 0, x, y, 4096, torch.tensor([247], device=d.device), values=False)
        deployed = dict(sampled=float((first.sampled-actual['sampled_policy'].cpu()).abs().max()),
                        belief=float((first.belief-actual['belief_policy'].cpu()).abs().max()))
        assert max(deployed.values()) < 2e-6, ('Deployment mismatch', last, deployed)
        checks.append(dict(target='A011', last=last, observer_schedule=err, deployment=deployed))
        print(json.dumps(checks[-1]), flush=True)
        del first, many, actual; clear(agent); gc.collect(); torch.cuda.empty_cache()
    # Cover the late four-ply region too, so the loaded coordinator never uses
    # its fallback cap of four for an unmeasured A011 depth.
    _, x, y = rows(62, 1, d.device)
    for actor in (0, 1):
        began = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        packet = observe_uniform(agent, 62, actor, x, y, torch.tensor([247]), edges=[0])
        torch.cuda.synchronize(); seconds = time.perf_counter()-began
        timings.append(dict(target='A011', last=62, actor=actor, batch=1,
                            seconds=seconds, seconds_per_pbs=seconds,
                            peak_gib=torch.cuda.max_memory_allocated()/2**30))
        del packet; clear(agent); gc.collect(); torch.cuda.empty_cache()
    raw_path = OUT/'benchmarks_all_measured.json'
    if not raw_path.exists():
        raw = json.loads((OUT/'benchmarks.json').read_text())
        atomic_json(raw_path, raw)
    else:
        raw = json.loads(raw_path.read_text())
    accepted = [r for r in raw if r['target'] != 'A011' or r['batch'] == 1]
    accepted += timings
    atomic_json(OUT/'benchmarks.json', accepted)
    result = dict(passed=True, checks=checks, late_region_timings=timings,
                  raw_timings='benchmarks_all_measured.json',
                  selection='A011: one distinct PBS per solve, all regions; HALF0/GSG unchanged',
                  reason='Full-budget A011 batch8 versus batch1 root action TV averaged 2.87% and 4.65%; preserve deployed batch1 policy.')
    atomic_json(OUT/'batch_selection.json', result)
    print(json.dumps(result), flush=True)


def main(a):
    if a.child: check(); return
    pid = json.loads((OUT/'worker_pid.json').read_text())['pid']
    assert b'run_pbs_general_d1.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    began = time.time(); os.kill(pid, signal.SIGSTOP)
    atomic_json(OUT/'batch_selection_pause.json', dict(worker_pid=pid, paused=True))
    try:
        with (OUT/'batch_selection.log').open('w') as f:
            result = subprocess.run([sys.executable, __file__, '--child'], stdout=f, stderr=subprocess.STDOUT, timeout=240)
        if result.returncode: raise RuntimeError('Final batch selection validation failed; inspect log')
    finally:
        os.kill(pid, signal.SIGCONT)
        atomic_json(OUT/'batch_selection_pause.json', dict(worker_pid=pid, paused=False, seconds=time.time()-began))
    print(json.dumps(dict(resumed=pid, seconds=time.time()-began)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--child', action='store_true'); main(p.parse_args())
