"""One-off authorized 6–8 GiB cleanup; checkpoint, thin, then resume 5v5.

Dry-run by default. No old games, scores, logs or resumable checkpoints removed.
"""
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path('/root/liars_poker')
sys.path.insert(0, str(REPO))
from scripts.showdown_retention import read, retire
from liars_poker.eval.neural_snapshot_queue import atomic_json

ROOT = REPO/'artifacts/showdown_rank6_hybrid34_20261029'
RUN = ROOT/'5v5-hybrid'
EVIDENCE = RUN/'approved_thinning_20261107.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(8*2**20): h.update(b)
    return h.hexdigest()


def plan():
    snapshots = sorted(p for p in (RUN/'snapshots').iterdir()
                       if p.is_dir() and (p/'READY.json').exists())
    assert snapshots
    names = {p.name for p in snapshots}
    assert '00074000i' in names, 'Frozen research reference missing'
    keep = {snapshots[0].name, '00074000i', *(p.name for p in snapshots[-2:])}
    keep.update(p.name for p in snapshots if int(p.name.rstrip('i')) % 10000 == 0)
    scores = [read(p) for p in (RUN/'sampled_evaluation').glob('*/summary.json')]
    best = {}
    for field in ('p_first', 'p_second', 'exploitability_estimate'):
        # p_first/p_second are ATTACKER win probabilities: lower is better.
        rows = [r for r in scores if field in r and r.get('snapshot') in names]
        assert rows, field
        best[field] = min(rows, key=lambda r:r[field])['snapshot']
        keep.add(best[field])
    keep.update(read(RUN/'storage_pins.json').get('snapshots', []))
    scored = {r.get('snapshot') for r in scores}
    keep.update(p.name for p in snapshots if p.name not in scored)
    summary = read(RUN/'summary.json')
    if summary.get('pending_snapshot'): keep.add(summary['pending_snapshot'])
    selected, total = [], 0
    for p in snapshots:
        assert re.fullmatch(r'\d{8}i', p.name)
        assert not p.is_symlink() and p.resolve().parent == (RUN/'snapshots').resolve()
        if p.name in keep: continue
        size = sum(q.stat().st_size for q in p.rglob('*') if q.is_file())
        # Bound this one-off operation to the approved approximate amount.
        if total+size > 8*2**30:
            keep.add(p.name); continue
        selected.append(dict(snapshot=p.name, bytes=size)); total += size
    return dict(keep=sorted(keep & names), remove=selected, logical_gib=total/2**30,
                best=best, free_before_gib=shutil.disk_usage(ROOT).free/2**30,
                iteration=summary.get('iteration'))


def main(apply):
    proposed = plan()
    print(json.dumps(dict(kind='cleanup_plan', **proposed)), flush=True)
    if not apply: return
    assert 0 < proposed['logical_gib'] <= 8
    marker = ROOT/'PAUSE'
    assert not marker.exists(), 'Respect existing user pause'
    state = read(ROOT/'rotation.json')
    assert state.get('allocation') == '5v5-hybrid' and state.get('stage') in ('running', 'checkpointing')
    marker.write_text('Authorized one-off snapshot thinning, 7 November; resume afterward.\n')
    atomic_json(EVIDENCE, dict(kind='waiting_for_checkpoint', plan=proposed, started_unix=time.time()))
    print('Waiting for existing queue to checkpoint and release ownership.', flush=True)
    with (ROOT/'owner.lock').open('a') as lock:
        until = time.monotonic()+900
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                if time.monotonic() >= until: raise TimeoutError('Queue did not reach a safe boundary')
                time.sleep(5)
        assert read(ROOT/'rotation.json').get('stage') == 'paused'
        checkpoint = RUN/'latest_checkpoint.pt.zst'
        assert checkpoint.is_file() and checkpoint.stat().st_size > 0
        checkpoint_stat = (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns)
        scores = {str(p):digest(p) for p in (RUN/'sampled_evaluation').glob('*/summary.json')}
        actual = plan()
        atomic_json(EVIDENCE, dict(kind='deleting_approved_intermediates', **actual))
        print(json.dumps(actual), flush=True)
        # Pin the research reference independently of future retention policies.
        pins = read(RUN/'storage_pins.json')
        pins['snapshots'] = sorted(set(pins.get('snapshots', [])) | {'00074000i'})
        atomic_json(RUN/'storage_pins.json', pins)
        for item in actual['remove']:
            retire(RUN/'snapshots'/item['snapshot'], RUN,
                   'User-approved 7 November 6–8 GiB thinning; first/every10k/best/latest2/74k retained')
        from liars_poker.training.prefix_storage import collect_unused, FORMAT, _read_component
        collect_unused(RUN/'.policy_components')
        import torch
        for name in actual['keep']:
            policy = RUN/'snapshots'/name/'average_policy'
            assert (RUN/'snapshots'/name/'READY.json').is_file()
            manifest = torch.load(policy/'hybrid_prefix.pt', map_location='cpu', weights_only=True)
            if manifest.get('storage') == FORMAT:
                for entry in manifest['components']:
                    path = policy/'prefix_components'/(entry['sha256']+'.zst')
                    assert path.is_file()
                    if name in ('00074000i', actual['keep'][-1]):
                        _read_component(path, entry, materialize=False)
        assert checkpoint_stat == (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns)
        assert all(Path(p).is_file() and digest(Path(p)) == value for p,value in scores.items())
        actual.update(kind='cleanup_verified', free_after_gib=shutil.disk_usage(ROOT).free/2**30,
            checkpoint_preserved=True, scores_preserved=True, reference_and_latest_checksums_verified=True)
        actual['reclaimed_gib'] = actual['free_after_gib']-actual['free_before_gib']
        atomic_json(EVIDENCE, actual)
        marker.unlink()
    # Original loop has exited; resume its existing configuration and checkpoint.
    session = 'showdown_55_after_thinning_20261107'
    assert subprocess.run(['tmux','has-session','-t',session], capture_output=True).returncode != 0
    command = f'{sys.executable} -u scripts/run_showdown_rotation.py --root {ROOT} --visit-minutes 60 >>{ROOT}/rotation.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(REPO),command], check=True)
    actual.update(kind='cleanup_verified_resume_launched', session=session, completed_unix=time.time())
    atomic_json(EVIDENCE, actual)
    print(json.dumps(actual), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--apply', action='store_true')
    main(p.parse_args().apply)
