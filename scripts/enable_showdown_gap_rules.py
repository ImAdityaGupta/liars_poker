"""Enable the authorized completed-publication stopping rule on named games."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.showdown_gap_stop import retire_if_goal_met

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--games', nargs='+', required=True)
    a = p.parse_args()
    for name in a.games:
        run = a.root/name
        assert (run/'summary.json').exists(), name
        rule = run/'stop_when_gap.json'
        temporary = rule.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(gap=.005, games_per_seat=1048576,
            reason='User authorized 0.5% stopping for the four existing active games on 31 October'), indent=2))
        temporary.replace(rule)
        parked = retire_if_goal_met(run)
        if parked:
            (run/'PAUSE').touch()
        print(json.dumps(dict(game=name, rule=json.loads(rule.read_text()), parked=parked)), flush=True)
