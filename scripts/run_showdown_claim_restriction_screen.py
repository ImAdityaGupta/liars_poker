"""One bounded screen under the existing GPU lock; restore production afterward."""
import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.eval.neural_snapshot_queue import snapshot_jobs, atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--launch', action='store_true')
    args = ap.parse_args()
    root = ROOT/'artifacts/showdown_rank6_hybrid34_20261029'
    out = ROOT/'artifacts/showdown_claim_restriction_20261103'
    out.mkdir(exist_ok=True)
    state = out/'status.json'
    if args.launch:
        assert not (root/'PAUSE').exists(), 'Respect pre-existing pause'
        assert subprocess.run(['tmux', 'has-session', '-t', '=claim_restriction_screen'], capture_output=True).returncode != 0
        atomic_json(state, dict(stage='waiting_for_checkpoint', updated_unix=time.time()))
        (root/'PAUSE').touch()
        cmd = f'cd {shlex.quote(str(ROOT))} && '+shlex.join([sys.executable, '-u', str(Path(__file__).resolve())])+f' >>{out}/screen.log 2>&1'
        try:
            subprocess.run(['tmux', 'new-session', '-d', '-s', 'claim_restriction_screen', cmd], check=True)
        except BaseException:
            (root/'PAUSE').unlink(missing_ok=True)
            raise
        print('Queued bounded screen; training will resume automatically', flush=True)
        return
    with (root/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            assert json.loads((root/'rotation.json').read_text())['stage'] == 'paused'
            targets = [('2v2', str(ROOT/'artifacts/showdown_web_20261028/2v2/00004250i/average_policy'))]
            for name in ('3v5-hybrid', '5v5-hybrid'):
                targets.append((name, snapshot_jobs(root/name)[0]['policy']))
            for name, policy in targets:
                atomic_json(state, dict(stage='evaluating', target=name, policy=policy, updated_unix=time.time()))
                command = [sys.executable, '-u', 'scripts/analyze_showdown_claim_restriction.py',
                    '--policy', policy, '--out', str(out/name), '--games', '65536',
                    '--batch', '2048', '--depths', '4']
                if name == '2v2':
                    command.append('2')
                subprocess.run(command, cwd=ROOT, check=True, timeout=720)
            atomic_json(state, dict(stage='complete', updated_unix=time.time()))
        except Exception as error:
            atomic_json(state, dict(stage='error', error=repr(error), updated_unix=time.time()))
            print(repr(error), flush=True)
        finally:
            (root/'PAUSE').unlink(missing_ok=True)
    cmd = f'cd {shlex.quote(str(ROOT))} && '+shlex.join([sys.executable, '-u',
        'scripts/run_showdown_rotation.py', '--root', str(root), '--visit-minutes', '60'])+f' >>{root}/rotation.log 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', 'showdown_after_claim_screen', cmd], check=True)
    print('Production rotation resumed', flush=True)


if __name__ == '__main__':
    main()
