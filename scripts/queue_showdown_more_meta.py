"""Queue both-seat rounds 5--8 after the separately queued 8k comparison."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def next_config(config, memory_bytes):
    result = dict(config)
    assert result['max_meta'] in (4, 8)
    assert result['updates'] == 2000 and result['deals'] == 32768
    # Ten dense FP16 columns at round eight need ~78.84 GiB. The actual
    # cgroup allowance is ~120.7 GiB; retain >=32 GiB for other host allocations.
    cap = min(88, memory_bytes / 2**30 - 32)
    assert cap >= 80, f'Insufficient verified host allowance: {memory_bytes / 2**30:.1f} GiB'
    result.update(max_meta=8, max_column_ram_gib=cap, snapshot_every=2000)
    return result


def announce(root, stage, **kwargs):
    save(root/'more_meta_queue.json', dict(stage=stage, first_round=5, last_round=8,
         seats=[0, 1], updated_unix=time.time(), **kwargs))


def work(root):
    neural = root.parent/'showdown_rank6_rotation_20261028'
    while read(root/'long_solve_queue.json').get('stage') != 'complete':
        if (root/'PAUSE_MORE_META').exists() or (root/'PAUSE_ROTATION').exists():
            announce(root, 'paused'); return
        announce(root, 'waiting_for_long_solve', preceding_stage=read(root/'long_solve_queue.json').get('stage'))
        time.sleep(30)
    # Wait until the preceding worker has released every GPU ownership lock.
    with (root/'rotation_owner.lock').open('a') as outer, (root/'owner.lock').open('a') as inner, (neural/'owner.lock').open('a') as gpu:
        for lock in (outer, inner, gpu):
            fcntl.flock(lock, fcntl.LOCK_EX)
        assert (read(root/'status.json').get('stage') in ('complete', 'queued_more_meta')
                or read(root/'config.json').get('max_meta') == 8)
    if (root/'PAUSE_MORE_META').exists() or (root/'PAUSE_ROTATION').exists():
        announce(root, 'paused'); return
    # Already approved operation: verified lossless archives of completed
    # intermediate exports only. No final policies or checkpoints are removed.
    subprocess.run([sys.executable, 'scripts/compress_completed_meta_intermediates.py'], cwd=REPO, check=True)
    with (root/'rotation_owner.lock').open('a') as outer, (root/'owner.lock').open('a') as inner, (neural/'owner.lock').open('a') as gpu:
        for lock in (outer, inner, gpu):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = read(root/'config.json')
        memory = int(Path('/sys/fs/cgroup/memory.max').read_text().strip())
        updated = next_config(config, memory)
        free = shutil.disk_usage(root).free / 2**30
        if free < 12:
            announce(root, 'disk_space_required', free_gib=free); return
        before = root/'config_before_round5.json'
        if not before.exists():
            save(before, config)
        save(root/'config.json', updated)
        save(root/'status.json', dict(stage='queued_more_meta', updated_unix=time.time()))
        announce(root, 'starting', column_ram_cap_gib=updated['max_column_ram_gib'],
             free_gib=free, updates=updated['updates'], snapshot_every=updated['snapshot_every'])
    command = [sys.executable, '-u', 'scripts/run_showdown_meta_rotation.py', '--neural', str(neural),
               '--meta', str(root), '--minutes', '1440', '--meta-only']
    announce(root, 'running', updates=2000, deals=32768)
    result = subprocess.run(command, cwd=REPO)
    stage = read(root/'status.json').get('stage')
    announce(root, 'complete' if stage == 'complete' and result.returncode == 0 else 'stopped',
              worker_stage=stage, returncode=result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args(); root = args.root.resolve()
    if args.launch:
        session = 'showdown_more_meta'
        assert subprocess.run(['tmux', 'has-session', '-t', '='+session], capture_output=True).returncode != 0
        command = shlex.join([sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root)])
        command += ' >>' + shlex.quote(str(root/'more_meta_queue.log')) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, command], check=True, cwd=REPO)
        print('Queued rounds 5--8 for both seats, after the 8k follow-up.'); return
    with (root/'more_meta_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(root/'more_meta_queue.json').get('stage') == 'complete':
            return
        try:
            work(root)
        except Exception as error:
            announce(root, 'error', error=repr(error)); raise


if __name__ == '__main__':
    main()
