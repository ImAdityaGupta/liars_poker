"""Resume existing queues after a VM restart; preserve recipes and artifacts."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

REPO = Path('/root/liars_poker')

def start(session, args, log):
    if subprocess.run(['tmux', 'has-session', '-t', '='+session], capture_output=True).returncode == 0:
        print('Already present:', session)
        return
    command = shlex.join([sys.executable, '-u', *args]) + ' >>' + shlex.quote(str(log)) + ' 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, command], cwd=REPO, check=True)

def main():
    p = argparse.ArgumentParser(); p.add_argument('role', choices=['meta', '35', '45']); a = p.parse_args()
    if a.role == 'meta':
        root = REPO/'artifacts/showdown_2v5_meta_20261031'
        start('showdown_meta_monitor', ['scripts/monitor_showdown_four_meta.py', '--root', str(root), '--port', '18807'], root/'monitor.log')
        subprocess.run([sys.executable, 'scripts/switch_showdown_meta_only.py'], cwd=REPO, check=True)
        return
    suffix, session, port, games = {
        '35': ('showdown_rank6_hybrid34_20261029', 'showdown_hybrid34', '18805', ['5v3-hybrid', '3v5-hybrid']),
        '45': ('showdown_rank6_hybrid45_20261031', 'showdown_hybrid45', '18806', ['5v4-hybrid', '4v5-hybrid']),
    }[a.role]
    root = REPO/'artifacts'/suffix
    configured=json.loads((root/'active_allocations.json').read_text())['allocations']
    active=[name for name in configured if not (root/name/'stopped_at_gap_goal.json').exists()]
    if a.role == '35' and active == ['5v5-hybrid']:
        games = active
    assert active == games, active
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert shutil.disk_usage(root).free > 15*2**30
        for game in games:
            assert (root/game/'latest_checkpoint.pt.zst').is_file()
        (root/'PAUSE').unlink(missing_ok=True)
    start(session, ['scripts/run_showdown_rotation.py', '--root', str(root), '--visit-minutes', '60'], root/'rotation.log')
    monitored=list(dict.fromkeys(['4v3-hybrid',*games,'5v3-hybrid','3v5-hybrid','3v4-hybrid'])) if a.role=='35' else games
    start(session+'_monitor', ['scripts/monitor_showdown_rotation.py', '--root', str(root), '--port', port, '--games', *monitored, '--visit-minutes', '60'], root/'monitor.log')
    print('Resumed', a.role)

if __name__ == '__main__':
    main()
