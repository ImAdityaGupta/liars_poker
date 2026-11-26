"""Top up saved C2 and its equal-edge adaptive opening forever.

No solver or policy identity changes. Every opening is loaded from disk;
only evaluation trajectories are added.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'equal_edge_allocation_20261124'
OLD = LAB/'deviation_allocation_20261124'
FIVE = LAB/'five_search_20261124'
ORDER = ('c2_uniform4', 'adaptive_equal_c2')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def next_batch(counts, pending=None):
    """Resume an interrupted batch; otherwise bring the least-scored arm up."""
    if pending and pending['candidate'] in ORDER and min(counts[pending['candidate']]) < pending['target']:
        return pending
    name = min(ORDER, key=lambda x: min(counts[x]))
    n = min(counts[name])
    return dict(candidate=name, target=192 if n < 192 else 192+64*((n-192)//64+1))


def folder(name):
    if name == 'c2_uniform4':
        return FIVE/name
    return (OUT if name == 'adaptive_equal_c2' else OLD)/name


def record_counts(name):
    result = []
    for seat in (1, 2):
        ids = sorted(int(p.stem.split('_')[1]) for p in (folder(name)/'records').glob(f'p{seat}_*.json'))
        assert ids == list(range(len(ids))), f'Non-contiguous saved scores: {name}/P{seat}'
        result.append(len(ids))
    return result


def verified_reference():
    row = read(OUT/'reference_c2.json')
    assert hashlib.sha256(Path(row['source']).read_bytes()).hexdigest() == row['opening_manifest_sha256']


def stop_owner(saved, script):
    """Retire one explicitly identified process and wait for file-lock release."""
    if not same(saved):
        return
    assert script in [Path(arg).name for arg in saved['command']]
    os.kill(saved['pid'], signal.SIGSTOP)
    # Neither old scheduler installs a SIGTERM handler: termination bypasses
    # their obsolete finally/resume action. Children continue independently.
    os.kill(saved['pid'], signal.SIGTERM)
    os.kill(saved['pid'], signal.SIGCONT)
    for _ in range(1200):
        if process_exited(saved):
            return
        time.sleep(.05)
    raise RuntimeError('Old finite scheduler did not exit')


def process_exited(saved):
    # During CUDA teardown /proc/cmdline can become empty before file locks
    # are released. Unlike same(), ignore command changes while awaiting exit.
    try:
        live = identity(saved['pid'])
        return live['start'] != saved['start'] or live['state'] == 'Z'
    except (OSError, IndexError):
        return True


def publish(job, child=None, **extra):
    atomic(OUT/'queue.json', dict(stage='running', indefinite=True, owner=identity(os.getpid()),
        child=child, job=job, order=list(ORDER), initial_per_seat=192, increment_per_seat=64,
        utc=utc(), **extra))


def wait_adopted(saved, name, job):
    if same(saved) and identity(saved['pid'])['state'] in ('T', 't'):
        os.kill(saved['pid'], signal.SIGCONT)
    while same(saved):
        publish(job, saved, active_candidate=name)
        time.sleep(20)
    assert min(record_counts(name)) >= 192, f'Adopted {name} worker exited before 192/seat; saved work retained'


def coordinator():
    import fcntl
    os.chdir(ROOT)
    lock = (OUT/'rotation_owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(OUT/'rotation_takeover.json')
    if not receipt:
        current = read(OUT/'queue.json')
        previous = read(OLD/'queue.json')
        assert same(current['owner']) and same(current['child']), 'Expected live opening job'
        assert same(previous['owner']) and same(previous['child']), 'Expected suspended allocation job'
        assert current['job'] == 'build_and_evaluate'
        assert all(identity(previous[k]['pid'])['state'] in ('T', 't') for k in ('owner', 'child'))
        receipt = dict(utc=utc(), initial=current, previous=previous)
        atomic(OUT/'rotation_takeover.json', receipt)
    stop_owner(receipt['initial']['owner'], 'queue_pbs_equal_edge_allocation.py')
    # Also disable the former allocation scheduler's automatic resume chain.
    stop_owner(receipt['previous']['owner'], 'queue_pbs_deviation_allocation.py')
    atomic(OLD/'queue.json', dict(stage='managed_by_indefinite_rotation', owner=identity(os.getpid()),
        utc=utc(), note='Saved worker resumes after the adaptive policy reaches 192/seat.'))
    wait_adopted(receipt['initial']['child'], 'adaptive_equal_c2', 'initial_build_and_evaluate')
    verified_reference()
    original = read(FIVE/'supervisor.json').get('child')
    if original and same(original):
        assert identity(original['pid'])['state'] in ('T', 't'), 'Original scorer must stay paused'
    wait_adopted(receipt['previous']['child'], 'deviation_cost', 'finish_allocation_to_192')
    verified_reference()
    # Keep a single scorer alive so plans and later-decision caches survive
    # all round-robin passes. Completed trajectories are atomic resume points.
    for attempt in range(3):
        with (OUT/'rotation_worker.log').open('a') as log:
            p = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--worker'],
                                 stdout=log, stderr=log, stdin=subprocess.DEVNULL)
            time.sleep(.1)
            while p.poll() is None:
                publish('indefinite_64_per_seat', identity(p.pid), retry=attempt)
                time.sleep(20)
        if p.returncode == 0:
            raise RuntimeError('Indefinite scorer unexpectedly exited normally')
        if attempt < 2:
            publish('retry_saved_scores', retry=attempt+1, exit_code=p.returncode)
            time.sleep(20)
    raise RuntimeError('Scorer failed three times; inspect rotation_worker.log. All scores retained.')


def scorer(check_only=False):
    import torch
    from scripts import run_pbs_deviation_allocation as allocation
    from scripts import run_pbs_equal_edge_allocation as equal
    from scripts.pbs_sog_committed import load_plan
    base = allocation.base
    torch.set_num_threads(4)
    specs = {s['name']: s for s in allocation.SPECS}
    identities = {s['name']: allocation.identity for s in allocation.SPECS}
    reports = {s['name']: allocation.REPORT for s in allocation.SPECS}
    c2 = next(s for s in base.SPECS if s['name'] == 'c2_uniform4')
    specs[c2['name']] = c2
    identities[c2['name']] = base.plan_identity
    reports[c2['name']] = equal.REPORT
    equal.configure()
    specs[equal.SPEC['name']] = equal.SPEC
    identities[equal.SPEC['name']] = allocation.identity
    reports[equal.SPEC['name']] = equal.REPORT
    verified_reference()
    if check_only:
        # Metadata checks while the GPU is occupied: no model/device creation.
        for name in ORDER:
            m = read(folder(name)/'manifest.json')
            assert m['spec'] == specs[name] and m['later_updates'] == 512
            for group in ('code', 'allocation_code'):
                for filename, digest in m['opening'].get(group, {}).items():
                    assert hashlib.sha256((ROOT/'scripts'/filename).read_bytes()).hexdigest() == digest
        m = read(folder('adaptive_equal_c2')/'manifest.json')['opening']
        assert hashlib.sha256(Path(equal.__file__).read_bytes()).hexdigest() == m['equal_edge_runner']
        print(json.dumps(dict(checked=True, counts={n:record_counts(n) for n in ORDER})))
        return
    import fcntl
    locks = []
    for directory in (OUT, OLD):
        lock = (directory/'worker.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    d, t, _, net = base.setup()
    from scripts.pbs55_runtime import Opponent55
    hybrid = Opponent55('artifacts/reference_hybrid152k/average_policy')
    plans, runtimes = {}, {}
    for name in ORDER:
        expected = dict(spec=specs[name], opening=identities[name](specs[name], net, 4096),
            later_updates=512, execution='commit_to_frontier_then_previous_own_action_gadget',
            attacker='StableActualD1', score_seed=2026112400, control='hybrid256_coefficient1')
        if name == 'c2_uniform4':
            # Original five-candidate manifests predate the explicit seed key;
            # they use this identical hard-coded seed schedule in base.evaluate.
            expected.pop('score_seed')
        assert read(folder(name)/'manifest.json') == expected, f'Frozen policy mismatch: {name}'
        # Loading only: this job has no path that constructs another opening.
        bank = FIVE/'openings'/specs[name]['plan'] if name == 'c2_uniform4' else folder(name)/'opening'
        atomic(OUT/'rotation_status.json', dict(utc=utc(), stage='loading_saved_opening', candidate=name))
        plans[name] = load_plan(bank, expected['opening'])
    pending = read(OUT/'rotation.json').get('batch')
    while True:
        counts = {n:record_counts(n) for n in ORDER}
        batch = next_batch(counts, pending)
        name, target = batch['candidate'], batch['target']
        atomic(OUT/'rotation.json', dict(utc=utc(), indefinite=True, batch=batch, counts=counts,
            order=list(ORDER), increment_per_seat=64, initial_per_seat=192))
        base.OUT, base.REPORT = folder(name).parent, reports[name]
        def event(**row):
            payload = dict(utc=utc(), **row)
            atomic(OUT/'rotation_status.json', payload)
            atomic(base.OUT/'status.json', payload)
            print(json.dumps(payload), flush=True)
        base.event = event
        event(stage='evaluation_batch', candidate=name, requested=target)
        runtimes[name] = base.evaluate(specs[name], plans[name], d, t, net, hybrid, target, runtimes.get(name))
        verified_reference()
        from scripts.report_pbs_equal_edge_difference import summarize
        summarize()
        pending = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--restart-with-c2', '--restart-rotation', action='store_true')
    a = parser.parse_args()
    if a.check_only or a.worker:
        scorer(check_only=a.check_only)
    elif a.launch or a.restart_with_c2:
        current = read(OUT/'queue.json')
        if a.restart_with_c2:
            assert current.get('job') == 'indefinite_64_per_seat', 'Only replace the evaluation rotation'
            assert same(current['owner']) and same(current['child']), 'Expected live rotation'
            assert '--worker' in current['child']['command']
            # Stop the owner first so it cannot restart the old worker. Every
            # finished trajectory is already saved atomically by the scorer.
            stop_owner(current['owner'], Path(__file__).name)
            stop_owner(current['child'], Path(__file__).name)
            counts = {n:record_counts(n) for n in ORDER}
            catchup = max(192, 64*((max(max(v) for v in counts.values())+63)//64))
            atomic(OUT/f'rotation_reconfigure_{time.time_ns()}.json', dict(utc=utc(), old_queue=current, counts=counts,
                catchup_target=catchup, order=list(ORDER),
                note='User requested C2 and equal-edge adaptive only; reuse saved policies and scores.'))
            atomic(OUT/'rotation.json', dict(utc=utc(), indefinite=True,
                batch=dict(candidate='c2_uniform4', target=catchup), counts=counts,
                order=list(ORDER), increment_per_seat=64, initial_per_seat=192))
        assert not (current.get('indefinite') and same(current['owner'])), 'Rotation already running'
        with (OUT/'rotation_owner.log').open('a') as log:
            p = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve())],
                stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        time.sleep(1)
        assert p.poll() is None, 'Owner failed; inspect rotation_owner.log'
        print(json.dumps(identity(p.pid)))
    else:
        try:
            coordinator()
        except Exception:
            atomic(OUT/'queue.json', dict(stage='failed', indefinite=True, owner=identity(os.getpid()),
                utc=utc(), error=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
