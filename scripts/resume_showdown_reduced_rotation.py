"""Apply the approved three-game rotation to the paused October 28 queue."""
import fcntl
import json
from pathlib import Path
import time

root = Path('artifacts/showdown_rank6_rotation_20261028')
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads((root/'rotation.json').read_text())
    assert state['stage'] == 'paused' and (root/'PAUSE').exists()
    backup = root/'rotation_before_reduced_queue.json'
    assert not backup.exists(), 'Migration already applied; inspect instead of repeating'
    backup.write_text(json.dumps(state, indent=2))
    config = dict(allocations=['3v3','2v4','4v2'],
                  dispositions={'3v2':'done','2v3':'parked'})
    (root/'active_allocations.json').write_text(json.dumps(config, indent=2))
    state.update(next_index=0, visit=state['visit']+1, allocation='3v3',
                 visit_started_unix=None, visit_deadline_unix=None,
                 updated_unix=time.time(), error=None)
    (root/'rotation.json').write_text(json.dumps(state, indent=2))
    (root/'PAUSE').unlink()
    print(json.dumps(dict(rotation=state, active=config), indent=2))
