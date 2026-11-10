"""Replay saved attackers at higher precision, then restore the paused rho run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path('/root/liars_poker')
OUT = BASE / 'artifacts/showdown_rank6_precision_20261027'
RHO = BASE / 'artifacts/cfr69_rho_meta_20261026'
MU = Path('artifacts/cfr69_mu_meta_20261026')
B = 'artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
J = 'artifacts/cfr69_opening_rollout_bench_20261020/j_policy'
MROOT = Path('artifacts/cfr69_nested_meta_20261021')
S = 'artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
SEED = 202610279

def read(p):
    return json.loads(Path(p).read_text())

def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, p)

def process(pid):
    try:
        fields = dict(x.split(':', 1) for x in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in x)
        return int(fields['PPid']), fields['State'].strip()[0]
    except FileNotFoundError:
        return None

def pause():
    state = read(RHO/'status.json')
    if state['status'] == 'paused' and (OUT/'pause.json').exists():
        prior = read(OUT/'pause.json')
        assert not any((v := process(p)) and v[1] != 'Z'
                       for p in [prior['pid'], *prior['descendants']]), 'Old rho processes still alive'
        return
    assert state['status'] == 'running' and state['stage'].startswith('column_'), state
    pid = int(state['pid'])
    assert b'run_cfr69_rho_meta.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    os.kill(pid, signal.SIGSTOP)
    descendants, pending = [], [pid]
    while pending:
        parent = pending.pop()
        for p in Path('/proc').glob('[0-9]*'):
            child = int(p.name)
            info = process(child)
            if info and info[0] == parent:
                os.kill(child, signal.SIGSTOP)
                descendants.append(child)
                pending.append(child)
    write(OUT/'pause.json', dict(time=time.time(), prior=state, pid=pid, descendants=descendants))
    for child in [*reversed(descendants), pid]:
        try:
            os.kill(child, signal.SIGTERM)
            os.kill(child, signal.SIGCONT)
        except ProcessLookupError:
            pass
    deadline = time.time() + 30
    while True:
        live = [p for p in [pid, *descendants] if (v := process(p)) and v[1] != 'Z']
        if not live or time.time() > deadline:
            break
        time.sleep(.5)
    assert not live, f'Rho processes still live: {live}'
    state.update(status='paused', updated=time.time(), error='Higher-sample saved-attacker replay; rho resumes automatically afterwards.')
    write(RHO/'status.json', state)

def jobs():
    targets = [('R06', B, 'artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000',
                'artifacts/cfr69_r_meta_20261024/evaluation_r06')]
    result = []
    for tag, suffix, snapshot, old in targets:
        early = Path(old)/'optimized_early_d1/early_policy.npz'
        for path in (Path(snapshot)/'complete.json', Path(snapshot)/'p2_first.npy',
                     Path(snapshot)/'p2_second_packed.npy', early, Path(suffix)/'metadata.json'):
            assert path.is_file(), path
        common = ['--blueprint', suffix, '--snapshot', snapshot, '--b-policy', B, '--j-policy', J,
                  '--m02', str(MROOT/'solve_m02/snapshot_01000'), '--latest-m', str(MROOT/'solve_m10/snapshot_06000'),
                  '--games', '524288', '--batch', '4096', '--seed', str(SEED)]
        for mode in ('optimized', 'direct'):
            args = common + ['--output', str(OUT/tag/mode)]
            args += ['--early', str(early)] if mode == 'optimized' else ['--only', 'D1']
            result.append(dict(tag=tag, mode=mode, script='scripts/evaluate_cfr69_r.py', args=args,
                               result=str(OUT/tag/mode/'metrics.json'), original=old))
    for tag, root, snapshot, early in (
        ('M10', MU/'release_comparison/m10_config', MROOT/'solve_m10/snapshot_06000', MU/'release_comparison/m10_first.npy'),
        ('mu11', MU, MU/'solve_mu11/snapshot_04000', MU/'evaluation_mu11/optimized_early_d1/p2_first_optimized.npy')):
        for p in (root/'frozen_s.json', snapshot/'complete.json', snapshot/'opening.npy', snapshot/'response.npy', early):
            assert p.is_file(), p
        args = ['--root', str(root), '--snapshot', str(snapshot), '--out', str(OUT/tag/'optimized'),
                '--early', str(early), '--games', '1048576', '--batch', '4096', '--seed', str(SEED)]
        result.append(dict(tag=tag, mode='optimized', script='scripts/evaluate_cfr69_mu.py', args=args,
                           result=str(OUT/tag/'optimized/metrics.json')))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--replace-running', type=int,
                    help='Replace the old queue, preserving all completed replay results')
    a = ap.parse_args()
    os.chdir(BASE)
    OUT.mkdir(exist_ok=True)
    if a.replace_running:
        old = a.replace_running
        assert old != os.getpid()
        assert b'run_showdown_precision_20261027.py' in Path(f'/proc/{old}/cmdline').read_bytes()
        os.kill(old, signal.SIGSTOP)
        children = [int(p.name) for p in Path('/proc').glob('[0-9]*')
                    if (v := process(int(p.name))) and v[0] == old and v[1] != 'Z']
        for child in children:
            cmd = Path(f'/proc/{child}/cmdline').read_bytes()
            assert b'evaluate_cfr69_r.py' in cmd and b'showdown_rank6_precision_20261027' in cmd, cmd
        write(OUT/'queue_override.json', dict(time=time.time(), old_pid=old,
            new_pid=os.getpid(), stopped_children=children, targets=['R06+B','M10+B','Mu11+S1'],
            note='Completed metrics retained; any interrupted unfinished replay restarts.'))
        for child in children:
            try: os.kill(child, signal.SIGTERM)
            except ProcessLookupError: pass
        os.kill(old, signal.SIGTERM)
        os.kill(old, signal.SIGCONT)
        deadline = time.time()+15
        while any((v := process(p)) and v[1] != 'Z' for p in [old, *children]):
            assert time.time() < deadline, 'Old queue did not exit'
            time.sleep(.2)
    lock = (OUT/'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = jobs()
    write(OUT/'plan.json', dict(seed=SEED, jobs=plan, method='Fixed saved optimized early attacker, own full D1 thereafter; no new values or optimization.'))
    if a.check:
        print(json.dumps(dict(checked_jobs=len(plan))))
        return
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    pause()
    started = time.time()
    try:
        for i, job in enumerate(plan):
            write(OUT/'status.json', dict(status='running', index=i, jobs=len(plan), tag=job['tag'],
                mode=job['mode'], started=started, updated=time.time(), pid=os.getpid()))
            with (OUT/(job['tag']+'_'+job['mode']+'.log')).open('a') as log:
                subprocess.run([sys.executable, '-u', job['script'], *job['args']], env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            print(json.dumps(dict(tag=job['tag'], mode=job['mode'], result=read(job['result']))), flush=True)
        import numpy as np
        x = np.load(OUT/'mu11/optimized/optimized_early_D1_samples.npy').astype(np.float64)
        y = np.load(OUT/'M10/optimized/optimized_early_D1_samples.npy').astype(np.float64)
        delta = x-y
        half = float(1.96*delta.std(ddof=1)/np.sqrt(len(delta)))
        summary = dict(scores={f"{j['tag']}_{j['mode']}":read(j['result']) for j in plan},
            paired_mu11_minus_M10=dict(mean=float(delta.mean()),ci95=[float(delta.mean())-half,float(delta.mean())+half]),
            games_p1=len(delta), seed=SEED, completed=time.time())
        write(OUT/'summary.json', summary)
        write(OUT/'status.json',dict(status='complete', started=started, completed=time.time(),jobs=len(plan)))
    except BaseException as exc:
        write(OUT/'status.json',dict(status='failed', error=repr(exc),updated=time.time()))
        raise
    finally:
        launched = subprocess.run(['bash','scripts/start_cfr69_rho.sh'], cwd=BASE)
        write(OUT/'rho_resume.json', dict(time=time.time(), returncode=launched.returncode))
        if launched.returncode: raise RuntimeError('Rho launcher failed; inspect rho_resume.json')

if __name__ == '__main__':
    main()
