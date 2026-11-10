"""Pause the source queue only after 4v2's 13k O4 and evaluation complete."""
import fcntl
import json
from pathlib import Path
import time

ROOT = Path('/root/liars_poker/artifacts/showdown_rank6_rotation_20261028')
RUN = ROOT/'4v2-hybrid'

def read(p):
    return json.loads(p.read_text()) if p.exists() else {}

if __name__ == '__main__':
    while True:
        ready = read(RUN/'snapshots/00013000i/READY.json')
        score = read(RUN/'sampled_evaluation/00013000i/summary.json')
        if ready.get('iteration') == 13000 and score.get('iteration') == 13000 and score.get('games_per_seat', 0) >= 1048576:
            (ROOT/'PAUSE').touch()
            (RUN/'PAUSE').touch()
            break
        time.sleep(1)
    with (ROOT/'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(ROOT/'rotation.json')
        assert state['stage'] == 'paused', state
        record = dict(paused_unix=time.time(), state=state, final_4v2_evaluation=score,
                      checkpoint=read(RUN/'controller_state.json'))
        (ROOT/'migration_pause_20261030.json').write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
