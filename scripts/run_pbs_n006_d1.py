"""Bounded, hidden-iterate D1 pilot for the frozen neural fit 6.

The coordinator waits for the existing matrix, validates on CUDA, runs the
pilot in a separate process, then resumes the checkpoint-paused learner.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import ROOT, TRAIN, make_agent, sha
from scripts.pbs_block_response_service import OpeningBank, BlockPopulation, BlockD1, BlockQueryStore, observe_block
from scripts.pbs_block_d1_eval import trajectory, assessment
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.run_pbs30 import atomic_json

OUT = Path('artifacts/pbs_n006_d1_20261116')
REPORT = Path('docs/experiments/showdown_rank6/2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md')


def event(file='status.json', **kw):
    OUT.mkdir(parents=True, exist_ok=True)
    kw['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    atomic_json(OUT/file, kw)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(kw)+'\n')
    print(json.dumps(kw), flush=True)


def note(message):
    with REPORT.open('a', encoding='utf8') as f:
        f.write('\n\n### '+time.strftime('%H:%M UTC', time.gmtime())+'\n\n'+message+'\n')


@torch.no_grad()
def gates(s):
    """Match the actual nonzero network's deployed refresh4 trajectory."""
    checks = []
    for last in (20, 49, 60):
        h = len(s.d); device = s.d.device; T = 9
        x = torch.rand(2, h, device=device); y = torch.rand_like(x)
        x /= x.sum(1, keepdim=True); y /= y.sum(1, keepdim=True)
        draws = torch.tensor([3, 7], device=device); tree = s.tree(last, 0)
        if s.terminal(last):
            policies, beliefs = [], []
            def capture(it, p, b):
                policies.append(p.clone()); beliefs.append(b.clone())
            s._engine(last, 0, 2).run(x, y, T, torch.arange(1, T+1, device=device), observer=capture)
            r = dict(trace=torch.stack(policies), belief_trace=torch.stack(beliefs))
            del policies, beliefs
        else:
            r = s.solve(last, 0, x, y, T, draws, values=False, trace=True)
        p = r['trace'].reshape(T, 2, tree.e, h)
        b = r['belief_trace'].reshape_as(p)
        ones = x.new_ones(T*2, h)
        reach = tree.reaches(p.reshape(T*2, tree.e, h), ones, ones)
        own = torch.where((tree.actors[tree.parent] == 0)[None, :, None],
                          reach[0][:, tree.parent], reach[1][:, tree.parent]).reshape_as(p)
        mean = (p*own*torch.arange(1, T+1, device=device)[:, None, None, None]).sum(0)/(T*(T+1)/2)
        expected = (mean.cpu(), p[draws-1, torch.arange(2, device=device)].cpu(),
                    b[draws-1, torch.arange(2, device=device)].cpu())
        del r, p, b, mean, reach, own, ones
        s.clear(); gc.collect(); torch.cuda.empty_cache()
        got = observe_block(s, last, x, y, T, draws, range(tree.e), range(tree.e), batch=2)
        actual = (got.mean[got.inverse], got.sampled, got.belief)
        errors = [float((a-b).abs().max()) for a, b in zip(actual, expected)]
        for a, b in zip(actual, expected): torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        checks.append(dict(last=last, terminal=s.terminal(last), errors=errors))
        event(kind='gpu_gate_passed', **checks[-1])
        del got, actual, expected; s.clear(); gc.collect(); torch.cuda.empty_cache()
    atomic_json(OUT/'gates.json', dict(passed=True, checks=checks))


def memory_guard(s, draw_count):
    bank_bytes = (1+2*draw_count)*s.tree(-1, 0).e*len(s.d)*4
    limit_path = Path('/sys/fs/cgroup/memory.max')
    current_path = Path('/sys/fs/cgroup/memory.current')
    limit = limit_path.read_text().strip() if limit_path.exists() else 'max'
    if limit != 'max':
        available = int(limit)-int(current_path.read_text())
        # Migration can leave tens of GiB of reclaimable file cache. Docker's
        # memory.current includes it; it is not all resident tensor memory.
        stats_path = Path('/sys/fs/cgroup/memory.stat')
        if stats_path.exists():
            stats = dict(line.split() for line in stats_path.read_text().splitlines())
            available += int(stats.get('inactive_file', 0))
        meminfo = Path('/proc/meminfo')
        if meminfo.exists():
            host = dict(line.split(':', 1) for line in meminfo.read_text().splitlines())
            available = min(available, int(host['MemAvailable'].split()[0])*1024)
        # Bank plus CPU trees, staging and evaluator caches. No swap reliance.
        if bank_bytes+24*2**30 > available:
            raise MemoryError(f'Opening bank {bank_bytes/2**30:.1f}GiB exceeds safe cgroup headroom {available/2**30:.1f}GiB')
    return bank_bytes


@torch.no_grad()
def run(a):
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if shutil.disk_usage(OUT).free < 8*2**30: raise RuntimeError('Below 8GiB disk guard')
    d, t, c = setup(); s = make_agent('N006', d, t, c, {}).search
    event(kind='gpu_validation'); gates(s)
    if a.gate_only: return
    started = time.perf_counter(); T = 512; P = a.particles; N = a.games; seed = 16162151
    construction = BlockPopulation(s, 0, T, P, seed=seed).draw_bank(0)
    rng = np.random.default_rng(seed+5000003)
    w = np.arange(1, T+1, dtype=float); w /= w.sum()
    scoring = torch.tensor(rng.choice(np.arange(1, T+1), 2*N, p=w))
    draws = torch.cat((construction, scoring))
    estimated_bytes = memory_guard(s, len(draws))
    identity = dict(policy='N006', model_sha256=sha(ROOT/'model_f0006.pt'), seed=seed,
                    updates=T, particles=P, refresh=4, method='neural_current_half_refresh4_v1',
                    service_sha256=sha('scripts/pbs_block_response_service.py'))
    atomic_json(OUT/'manifest.json', dict(**identity, games_per_seat=N, seconds_limit=a.seconds,
        opening_ram_gib=estimated_bytes/2**30, scoring_seed=seed+5000003,
        construction_draws=construction.tolist(), scoring_draws=scoring.tolist(),
        scoring='Independent hidden draws; exact compatible-hand integration; unit hybrid rollout controls'))
    event(kind='shared_opening', updates=T, sampled_draws=len(draws), ram_gib=estimated_bytes/2**30)
    bank = OpeningBank.build(s, T, draws, log=event)
    opening_seconds = time.perf_counter()-started
    small = OpeningBank(bank.mean, bank.sampled[:P], bank.belief[:P], construction, T)
    event(kind='opening_ready', seconds=opening_seconds, ram_gib=bank.bytes/2**30)
    # Only construction draws and the exact population mean enter the attacker.
    # The remaining sampled policies are accessible only to the scoring code.
    stores = [BlockQueryStore(OUT/f'queries_p{seat+1}.sqlite', dict(**identity, seat=seat)) for seat in (0, 1)]
    attackers = [BlockD1(BlockPopulation(s, seat, T, P, seed=seed, batch=4, store=stores[seat],
        log=event, deadline=started+a.seconds, opening_bank=small)) for seat in (0, 1)]
    controls = HybridRolloutControls(Opponent55(path='artifacts/reference_hybrid152k/average_policy'), t,
        counts=(1024, 4096), seed=seed+900000007, inference_rows=65536)
    records = []; limited = False
    try:
        for game in range(N):
            for seat in (0, 1):
                if time.perf_counter() >= started+a.seconds: limited = True; break
                ix = P+2*game+seat
                event(kind='game_start', seat=seat, game=game+1, total=N, completed=len(records))
                try:
                    r = trajectory(s, attackers[seat], seat, bank.sampled[ix], bank.belief[ix],
                                   seed+1009*game+701*seat, controls, event)
                except TimeoutError: limited = True; break
                r.update(seat=seat, game=game+1); records.append(r)
                for store in stores: store.commit()
                atomic_json(OUT/'records.json', records)
                atomic_json(OUT/'partial.json', assessment(records, False))
                event(kind='game_complete', completed=len(records), total=2*N, **r)
            if limited: break
        result = assessment(records, len(records) == 2*N)
        result.update(seconds=time.perf_counter()-started, opening_seconds=opening_seconds,
                      controls=controls.stats(), records=len(records), requested=2*N, budget_limited=limited)
        atomic_json(OUT/'results.json', result)
        note(f'N006: {len(records)}/{2*N} trajectories in {result["seconds"]/60:.1f} minutes; '
             f'shared opening {opening_seconds/60:.1f} minutes. Full results:\n\n```json\n'+json.dumps(result, indent=2)+'\n```')
        event(kind='complete', result=result)
    finally:
        for store in stores: store.close()


def read(path):
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return {}


def coordinator(a):
    lock = (OUT/'coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while read(ROOT/'supervisor.json').get('kind') != 'complete':
        if read(ROOT/'failure.json'):
            event(file='queue.json', kind='blocked', reason='Matrix failed; GPU work held for review'); return
        launch = read(ROOT/'launch.json')
        if launch.get('pid') and not Path(f'/proc/{launch["pid"]}').exists():
            event(file='queue.json', kind='blocked', reason='Matrix supervisor exited without completion'); return
        event(file='queue.json', kind='waiting_for_matrix', next=['N006 D1:16 per seat', 'resume dense learner'])
        time.sleep(60)
    event(file='queue.json', kind='running_d1')
    with (OUT/'worker.log').open('a') as f:
        worker = subprocess.Popen([sys.executable, '-u', __file__, '--run', '--games', str(a.games),
            '--particles', str(a.particles), '--seconds', str(a.seconds)], stdout=f, stderr=subprocess.STDOUT)
        atomic_json(OUT/'worker_pid.json', dict(pid=worker.pid))
        try: code = worker.wait(timeout=a.seconds+1200)
        except subprocess.TimeoutExpired:
            worker.terminate()
            try: worker.wait(timeout=30)
            except subprocess.TimeoutExpired: worker.kill(); worker.wait()
            code = 124
    event(file='queue.json', kind='resuming_learning', d1_exit_code=code)
    if code: note(f'D1 worker exited {code}; see worker.log/failure.json. No partial score is treated as a completed fixed-N evaluation. Resuming unchanged dense learner.')
    assert (TRAIN/'checkpoint.pt').exists(), 'Do not accidentally start fresh'
    assert read(TRAIN/'gates.json').get('passed')
    # Removing the explicit pause marker resumes the already authorized run;
    # no checkpoint, policy, or experimental result is removed.
    (TRAIN/'PAUSE').unlink(missing_ok=True)
    with (TRAIN/'supervisor.log').open('a') as f:
        child = subprocess.Popen([sys.executable, '-u', 'scripts/queue_pbs_dense_data.py',
            '--out', str(TRAIN), '--source', 'artifacts/pbs_current_half_20261116/checkpoint.pt'],
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    atomic_json(TRAIN/'launch.json', dict(pid=child.pid, resumed_after='N006 D1'))
    for _ in range(90):
        worker = read(TRAIN/'worker_pid.json'); pid = worker.get('pid')
        if child.poll() is not None: raise RuntimeError('Training supervisor failed to resume')
        if pid and Path(f'/proc/{pid}/cmdline').exists() and b'run_pbs_dense_data.py' in Path(f'/proc/{pid}/cmdline').read_bytes():
            event(file='queue.json', kind='learning_resumed', supervisor_pid=child.pid, worker_pid=pid, d1_exit_code=code)
            note(f'Dense learner resumed from its saved checkpoint: supervisor {child.pid}, worker {pid}. No learning reset.'); return
        time.sleep(1)
    raise RuntimeError('Could not verify resumed learner process')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true'); parser.add_argument('--launch', action='store_true')
    parser.add_argument('--gate-only', action='store_true')
    parser.add_argument('--games', type=int, default=16); parser.add_argument('--particles', type=int, default=8)
    parser.add_argument('--seconds', type=float, default=7200)
    a = parser.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    try:
        if a.launch:
            with (OUT/'coordinator.log').open('a') as f:
                child = subprocess.Popen([sys.executable, '-u', __file__, '--games', str(a.games),
                    '--particles', str(a.particles), '--seconds', str(a.seconds)], stdin=subprocess.DEVNULL,
                    stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            atomic_json(OUT/'launch.json', dict(pid=child.pid)); print(json.dumps(dict(pid=child.pid)))
        elif a.run or a.gate_only: run(a)
        else: coordinator(a)
    except Exception:
        event(kind='failed', error=traceback.format_exc())
        atomic_json(OUT/'failure.json', dict(error=traceback.format_exc())); raise
