"""Versioned per-round mu solve schedules, independent of immutable rollout settings."""
import json
from pathlib import Path

def solve_plan(root: Path, meta: int):
    plan=dict(updates=2000,microbatch_schedule='2x1000,3x1000',batch=32768,snapshot_every=500)
    override=root/'solve_schedule.json'
    if override.exists():
        change=json.loads(override.read_text())
        if meta>=int(change['from_meta']):
            plan.update(updates=int(change['updates']),microbatch_schedule=change['microbatch_schedule'])
    stages=[tuple(map(int,s.split('x'))) for s in plan['microbatch_schedule'].split(',')]
    if any(n<1 or k<1 for n,k in stages) or sum(k for n,k in stages)!=plan['updates']:
        raise ValueError('Invalid mu update schedule')
    if plan['updates']%plan['snapshot_every']:
        raise ValueError('Final update must be a snapshot boundary')
    return plan

def final_snapshot(root: Path, meta: int):
    return root/f'solve_mu{meta:02d}'/f"snapshot_{solve_plan(root,meta)['updates']:05d}"
