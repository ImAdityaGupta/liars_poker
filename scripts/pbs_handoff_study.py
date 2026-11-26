"""Matched suffix experiments, isolated from the running precision campaign.

Opening and suffix searches remain separate. The attacker's model is always
N006; it never receives the scoring hand distribution or private search draw.
"""
import copy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import torch

from scripts.pbs_dense_collection import DenseDataSearch
from scripts.pbs_d1_precision import save_state


class FourPlyCurrentHalf(DenseDataSearch):
    """Change depth only; keep the CURRENT-belief half-mixture backups."""
    def depth(self, last):
        return super().depth(last) if self.terminal(last) else 4


class HandoffSearch:
    def __init__(self, opening, suffix, recorder=None):
        self.opening, self.suffix, self.recorder = opening, suffix, recorder
        self.history = 0

    def __getattr__(self, name):
        return getattr(self.suffix, name)

    def tree(self, last, actor):
        return (self.opening if last < 0 else self.suffix).tree(last, actor)

    def solve(self, last, actor, x, y, updates, *args, **kw):
        assert last >= 0, 'The opening must be supplied from the frozen prefix'
        # walk() logs a raise just AFTER the boundary solve. Include it here.
        history = self.history | (1 << last)
        assert history.bit_count() % 2 == actor
        record=dict(history=str(history), last=last, actor=actor,
                x=x.detach().cpu().clone(), y=y.detach().cpu().clone(),
                updates=updates, depth=self.suffix.depth(last))
        result=self.suffix.solve(last, actor, x, y, updates, *args, **kw)
        record['depth']=self.suffix.tree(last,actor).depth
        if hasattr(self.suffix.tree(last,actor),'extensions'):
            record['expanded_public_frontiers']=list(self.suffix.tree(last,actor).extensions)
        if getattr(self.suffix,'last_selection',None) is not None:
            record['selection']=self.suffix.last_selection
        if self.recorder:self.recorder(record)
        return result

    def clear(self):
        self.suffix.clear()

    def action(self, event):
        if event.get('kind') == 'd1_game_action':
            self.history |= 1 << (event['latest_claim']-1)


def snapshot_sqlite(source, destination):
    """Consistent committed snapshot, including WAL; never copy live db bytes."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True)) as src:
        with closing(sqlite3.connect(temporary)) as dst:
            src.backup(dst)
            assert dst.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    temporary.replace(destination)


def statistics(rows):
    """Fixed unit reply control; descriptive intervals during the screen."""
    result = {}
    for seat in (0, 1):
        subset = [r for r in rows if r['seat'] == seat]
        by_tag = {}
        tags=['N006','HALF2','HALF4']+sorted({r['variant'] for r in subset}-{'N006','HALF2','HALF4'})
        for tag in tags:
            chosen = [r for r in subset if r['variant'] == tag]
            scores = np.array([r['score']+r['controls'][-1] for r in chosen])
            if not len(scores):
                continue
            se = float(scores.std(ddof=1)/np.sqrt(len(scores))) if len(scores)>1 else None
            by_tag[tag] = dict(n=len(scores), win_percent=100*float(scores.mean()),
                ci95=None if se is None else (100*(scores.mean()+np.array([-1,1])*1.96*se)).tolist(),
                seconds=sum(r.get('seconds',0) for r in chosen))
        baseline = {r['game']:r for r in subset if r['variant']=='N006'}
        paired = {}
        for tag in tags[1:]:
            values = [r['score']+r['controls'][-1]-baseline[r['game']]['score']-
                baseline[r['game']]['controls'][-1] for r in subset
                if r['variant']==tag and r['game'] in baseline]
            if values:
                a=np.array(values);se=float(a.std(ddof=1)/len(a)**.5) if len(a)>1 else None
                paired[tag]=dict(n=len(a), gain_pp=100*float(a.mean()),
                    ci95=None if se is None else (100*(a.mean()+np.array([-1,1])*1.96*se)).tolist())
        result[f'p{seat+1}']=dict(individual=by_tag,paired=paired)
    return result


def splice_prefix(reference_tree,reference_policy,candidate_tree,candidate_policy,plies=2):
    """Common full-action public prefix, with the same continuation for all arms."""
    edges=torch.cat([level['edges'] for level in reference_tree.levels[:plies]])
    other=torch.cat([level['edges'] for level in candidate_tree.levels[:plies]])
    assert torch.equal(edges,other)
    for field in ('parent','column'):
        assert torch.equal(getattr(reference_tree,field)[edges],getattr(candidate_tree,field)[other])
    result=reference_policy.clone();result[:,edges]=candidate_policy[:,other]
    return result
