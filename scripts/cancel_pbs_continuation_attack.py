"""User-authorized cancellation of the C2/C4 evaluation, retaining results."""
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
from scripts.queue_pbs_continuation_attack import OUT, update_report


def main():
    path = OUT / 'queue.json'
    row = json.loads(path.read_text())
    if row.get('stage') == 'cancelled_by_user':
        print(json.dumps(row)); return
    owner = row.get('owner')
    stopped = []
    if owner and same(owner):
        assert any(x.endswith('queue_pbs_continuation_attack.py') for x in owner['command'])
        os.kill(owner['pid'], signal.SIGSTOP)
        for _ in range(100):
            if identity(owner['pid'])['state'] in ('T', 't'): break
            time.sleep(.01)
        else: raise RuntimeError('Owner did not stop')
        # Read again only after the owner is stopped: its running list is stable.
        row = json.loads(path.read_text())
    workers = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try: rec = identity(int(p.name))
        except (OSError, ValueError): continue
        if any(x.endswith('run_pbs_continuation_attack.py') for x in rec['command']):
            workers.append(rec)
    for rec in workers + ([owner] if owner and same(owner) else []):
        if not same(rec): continue
        os.kill(rec['pid'], signal.SIGTERM)
        os.kill(rec['pid'], signal.SIGCONT)
        for _ in range(100):
            if not same(rec) or identity(rec['pid'])['state'] == 'Z': break
            time.sleep(.05)
        else: os.kill(rec['pid'], signal.SIGKILL)
        stopped.append(rec['pid'])
    scores = {}
    for c in ('C4', 'C2'):
        for s in (1, 2):
            folder = OUT / f'{c}_p{s}'
            result = json.loads((folder/'result.json').read_text())
            scores[f'{c}_p{s}'] = result['score']
            if result.get('stage') != 'complete':
                result.update(stage='cancelled_by_user', utc=utc())
                atomic(folder/'result.json', result)
                atomic(folder/'status.json', dict(stage='cancelled_by_user', utc=utc(),
                    completed=result['score']['n'], requested=result['requested']))
    row.update(stage='cancelled_by_user', utc=utc(), stopped_pids=stopped,
               running=[], note='User cancelled C2/C4 attacker evaluation; saved scores and all artifacts retained.',
               scores=scores)
    atomic(path, row)
    update_report()
    print(json.dumps(row))


if __name__ == '__main__': main()
