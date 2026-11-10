"""Set live edge budgets only for currently eligible games; retain an audit."""
import argparse
import json
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--target',type=int,default=8000000)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.target<=0:parser.error('Positive edge target required')
    root=args.root.resolve()
    names=read(root/'active_allocations.json')['allocations']
    audit=dict(unix=time.time(),target=args.target,rotation=read(root/'rotation.json'),games={})
    for name in names:
        run=root/name
        assert run.parent==root and run.is_dir()
        goal=read(run/'stopped_at_gap_goal.json')
        summary=read(run/'summary.json')
        control=read(run/'edge_target.json')
        entry=dict(iteration=summary.get('iteration'),observed_target=summary.get('edge_controller',{}).get('target_edges'),
                   control_before=control,goal=goal,
                   tuned_target=read(run/'warm_batch_tuning/selected.json').get('edge_target'))
        if goal:
            entry['action']='parked; unchanged'
        elif not args.check:
            save(run/'edge_target.json',dict(edge_target=args.target,
                 reason='User-requested 8M promotion of active games, 30 October',updated_unix=time.time()))
            entry['action']='live budget set'
        audit['games'][name]=entry
    if not args.check:
        save(root/f'active_budget_{int(time.time())}.json',audit)
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
