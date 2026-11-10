"""Promote a paused hybrid queue to 8M and resume its existing visit."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from liars_poker.eval.neural_snapshot_queue import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--showdown-three', action='store_true')
    args = parser.parse_args()
    root = REPO / ('artifacts/showdown_rank6_rotation_20261028' if args.showdown_three
                   else 'artifacts/showdown_rank6_hybrid34_20261029')
    expected = (['2v4-hybrid', '4v2-hybrid', '3v3-hybrid'] if args.showdown_three
                else ['3v4-hybrid', '4v3-hybrid'])
    session = 'showdown_r6_rotation' if args.showdown_three else 'showdown_hybrid34'
    with (root / 'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads((root / 'rotation.json').read_text())
        assert state['stage'] == 'paused', state
        assert (root / 'PAUSE').exists()
        names = json.loads((root / 'active_allocations.json').read_text())['allocations']
        assert names == expected
        assert subprocess.run(['tmux', 'has-session', '-t', '=' + session],
                              capture_output=True).returncode != 0
        audit = dict(time=time.time(), rotation_before=state, summaries={})
        for name in names:
            run = root / name
            assert not (run / 'edge_target.json').exists(), 'Per-run override would shadow root'
            audit['summaries'][name] = json.loads((run / 'summary.json').read_text())
            assert audit['summaries'][name]['edge_controller']['target_edges'] == 4_000_000
        atomic_json(root / 'promotion_8m_20261029.json', audit)
        controls = ([root / name / 'edge_target.json' for name in names] if args.showdown_three
                    else [root / 'edge_target.json'])
        for control in controls:
            atomic_json(control, dict(edge_target=8_000_000,
                        reason='User-requested doubling to 8M for active hybrids, 29 October'))
        atomic_json(root / 'rotation.json', {**state, 'intended_edges_per_update':8_000_000})
        (root / 'PAUSE').unlink()
    command = (f'{sys.executable} -u scripts/run_showdown_rotation.py '
               f'--root {root} --visit-minutes 60 >>{root}/rotation.log 2>&1')
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, command],
                   cwd=REPO, check=True)
    print(json.dumps(dict(target=8_000_000, allocations=names, resumed=state['allocation'])))


if __name__ == '__main__':
    main()
