"""Reload reporting at a saved round boundary, then continue the same learner."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.queue_pbs_pairwise_matrix import resume_training, session_exists
from scripts.run_pbs30 import atomic_json


def main(a):
    os.chdir('/root/liars_poker')
    training = Path(f'artifacts/pbs_strong_{a.arm}_20261112')
    out = training / 'opening_telemetry_reload'
    out.mkdir(exist_ok=True)
    name = f'pbs_opening_telemetry_{a.arm}'
    pause = training / 'PAUSE'
    if a.launch:
        if session_exists(name):
            print('Reporting reload already queued')
            return
        if pause.exists():
            raise RuntimeError('A pre-existing pause request needs separate handling')
        command = shlex.join([sys.executable, '-u', __file__, '--arm', a.arm])
        command += ' >> ' + shlex.quote(str(out / 'supervisor.log')) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', name, '-c', os.getcwd(), command], check=True)
        print('Queued reporting-only reload after current round; training resumes automatically')
        return

    import fcntl
    if pause.exists():
        raise RuntimeError('Another pause request appeared before queue start')
    atomic_json(out / 'supervisor.json', dict(kind='waiting_for_round_boundary', resume=True,
                purpose='Save opening behaviour during existing searches; no extra solves'))
    pause.touch()
    with Path('artifacts/pbs_dual_gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = json.loads((training / 'status.json').read_text())
        if status.get('kind') != 'paused':
            pause.unlink(missing_ok=True)
            raise RuntimeError('Learner did not reach its clean pause boundary: ' + str(status.get('kind')))
        pause.unlink()
        fcntl.flock(lock, fcntl.LOCK_UN)
    resume_training(a.arm, out, training, 0, None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['A', 'B'], required=True)
    parser.add_argument('--launch', action='store_true')
    main(parser.parse_args())
