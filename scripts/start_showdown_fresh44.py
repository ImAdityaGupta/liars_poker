"""Park 5v2 and start the requested fresh 4v4 comparison after a clean pause."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/root/liars_poker')
QUEUE = ROOT / 'artifacts/showdown_rank6_rotation_20261028'


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    session = 'showdown_r6_rotation'
    monitor = 'showdown_r6_monitor'
    names = ['4v4-hybrid', '2v5-hybrid']
    games = names + ['5v2-hybrid', '2v4-hybrid', '3v3-hybrid', '4v2-hybrid', '2v3-hybrid', '3v2']
    with (QUEUE / 'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(QUEUE / 'rotation.json')
        assert (QUEUE / 'PAUSE').exists() and previous['stage'] == 'paused'
        assert not (QUEUE / '4v4-hybrid').exists(), 'Fresh start must not overwrite an existing run'
        assert not (QUEUE / 'edge_target.json').exists(), 'Shared override would bypass the fresh ramp'
        assert subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode != 0
        config = read(QUEUE / 'active_allocations.json')
        save(QUEUE / 'fresh44_before.json', dict(state=previous, queue=config))
        config['allocations'] = names
        config.setdefault('dispositions', {})['5v2-hybrid'] = 'Parked at user request after crossing 0.5% D1 gap; checkpoint and publications retained'
        save(QUEUE / 'active_allocations.json', config)
        save(QUEUE / 'rotation.json', dict(stage='queue_changed', allocation=names[0], next_index=0,
             visit=previous.get('visit', 0)+1, updated_unix=time.time()))
        subprocess.run(['tmux', 'kill-session', '-t', monitor], check=False)
        (QUEUE / 'PAUSE').unlink()
    commands = [
        (session, f'{sys.executable} -u scripts/run_showdown_rotation.py --root {QUEUE} --visit-minutes 60 >>{QUEUE}/rotation.log 2>&1'),
        (monitor, f'{sys.executable} -u scripts/monitor_showdown_rotation.py --root {QUEUE} --port 18804 --visit-minutes 60 --games {" ".join(games)} >>{QUEUE}/monitor.log 2>&1')
    ]
    for name, command in commands:
        subprocess.run(['tmux', 'new-session', '-d', '-s', name, command], cwd=ROOT, check=True)
    save(QUEUE / 'fresh44_launch.json', dict(active=names, display=games, launched_unix=time.time()))
    print(json.dumps(dict(active=names, port=18804)), flush=True)


if __name__ == '__main__':
    main()
