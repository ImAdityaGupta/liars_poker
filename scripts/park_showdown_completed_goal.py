"""Park one authorized game at an already completed goal without pausing its queue."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.showdown_gap_stop import retire_if_goal_met


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--gap', type=float, default=.005)
    args = parser.parse_args()
    assert (args.run/'summary.json').exists(), 'Require an existing trained run'
    rule = args.run/'stop_when_gap.json'
    if rule.exists():
        assert json.loads(rule.read_text())['gap'] == args.gap
    else:
        temporary = rule.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(gap=args.gap, games_per_seat=1048576,
            reason='User requested parking after completed gap target'), indent=2))
        temporary.replace(rule)
    assert retire_if_goal_met(args.run), 'Latest completed publication has not met the requested goal'
    (args.run/'PAUSE').touch()
    print((args.run/'stopped_at_gap_goal.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
