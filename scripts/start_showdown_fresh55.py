"""Replace the cleanly paused 5v3/3v5 queue with authorized fresh 5v5 training."""
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'artifacts/showdown_rank6_hybrid34_20261029'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def start(session, args, log):
    command = shlex.join([sys.executable, '-u', *args]) + ' >>' + shlex.quote(str(log)) + ' 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, command], cwd=REPO, check=True)


def main():
    session = 'showdown_hybrid34'
    assert subprocess.run(['tmux', 'has-session', '-t', '='+session], capture_output=True).returncode != 0
    with (ROOT/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (ROOT/'PAUSE').exists()
        state = read(ROOT/'rotation.json')
        assert state['stage'] == 'paused', state
        assert shutil.disk_usage(ROOT).free > 25 * 2**30
        config = read(ROOT/'active_allocations.json')
        record = ROOT/'queue_change_before_5v5_20261101.json'
        if not record.exists():
            save(record, dict(state=state, config=config))
        for name in ('5v3-hybrid', '3v5-hybrid'):
            assert (ROOT/name/'latest_checkpoint.pt.zst').is_file()
            (ROOT/name/'PAUSE').touch()
            config.setdefault('dispositions', {})[name] = 'Parked at user request, November 1; checkpoint preserved'
        assert not (ROOT/'edge_target.json').exists(), 'Shared override would bypass fresh ramp'
        config['allocations'] = ['5v5-hybrid']
        save(ROOT/'active_allocations.json', config)
        save(ROOT/'efficiency.json', dict(tune_inference=True))
        save(ROOT/'rotation.json', dict(stage='queue_changed', allocation='5v5-hybrid', next_index=0,
             visit=state.get('visit', 0)+1, updated_unix=time.time()))
        (ROOT/'PAUSE').unlink()
    subprocess.run(['tmux', 'kill-session', '-t', '=showdown_hybrid34_monitor'], check=False)
    start(session, ['scripts/run_showdown_rotation.py', '--root', str(ROOT), '--visit-minutes', '60'], ROOT/'rotation.log')
    start('showdown_hybrid34_monitor', ['scripts/monitor_showdown_rotation.py', '--root', str(ROOT),
          '--port', '18805', '--visit-minutes', '60', '--games', '5v5-hybrid', '5v3-hybrid',
          '3v5-hybrid', '4v3-hybrid', '3v4-hybrid'], ROOT/'monitor.log')
    save(ROOT/'queue_change_5v5_20261101.json', dict(active=['5v5-hybrid'], paused=['5v3-hybrid','3v5-hybrid'],
         started_unix=time.time(), port=18805))
    print('5v5-only queue launched; automatic GPU smoke, evaluator check and batch sweep precede training.')


if __name__ == '__main__':
    main()
