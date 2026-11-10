"""Persistently park a game after a completed D1 publication meets its target."""
import json
import math
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def retire_if_goal_met(run, boundary=None):
    run = Path(run)
    marker = run / 'stopped_at_gap_goal.json'
    if marker.exists():
        return True
    rule = read(run / 'stop_when_gap.json')
    if not rule:
        return False
    threshold = float(rule['gap'])
    required = int(rule.get('games_per_seat', 1048576))
    if not math.isfinite(threshold) or required < 1:
        raise ValueError('Invalid gap stopping rule')
    candidates = []
    for path in (run / 'sampled_evaluation').glob('*/summary.json'):
        score = read(path)
        iteration = score.get('iteration', -1)
        if boundary is not None and iteration != boundary:
            continue
        if score.get('games_per_seat', 0) < required or score.get('depth') != 1:
            continue
        if not (run/'snapshots'/path.parent.name/'READY.json').exists():
            continue
        candidates.append((iteration, path, score))
    if not candidates:
        return False
    iteration, path, score = max(candidates, key=lambda row: row[0])
    gap = float(score['exploitability_estimate'])
    if not math.isfinite(gap) or gap > threshold:
        return False
    record = dict(reason='completed D1 gap reached user target', iteration=iteration,
                  gap=gap, threshold=threshold, games_per_seat=score['games_per_seat'],
                  score_path=str(path), stopped_unix=time.time())
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(marker)
    return True
