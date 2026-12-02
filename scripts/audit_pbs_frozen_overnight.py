"""Read completed games only: fixed-prefix overnight review and paired attacks."""
import json
import math
from pathlib import Path
from scripts.control_pbs_frozen_matrix import OUT,LAB
from scripts.control_pbs_leaf_study import utc
from scripts.pbs_frozen_checkpoint_stats import stat,completed_prefix,with_192_checkpoint


def read(p):return json.loads(p.read_text())


def pool(folder,seat):
    rows=[read(p) for p in sorted((folder/'records').glob(f'p{seat+1}_*.json'))]
    assert [r['index'] for r in rows]==list(range(len(rows)))
    return rows


def main():
    data=read(OUT/'result.json');pairs=[]
    for p in data['pairs']:
        if p.get('historical'):pairs.append(p);continue
        if p['scored_per_seat']:
            checked=completed_prefix(str(OUT/'matches'/f"{p['left']}__{p['right']}"),p['scored_per_seat'])
            assert abs(checked['balanced']-p['balanced'])<1e-10
            assert abs(checked['half_pp']-p['half_pp'])<1e-10
        pairs.append(with_192_checkpoint(p,OUT))
    folders={'G0':LAB/'gadget_zero_20261126/refit/eval_4096',
        'G100':LAB/'matrix_refit_20261125/refit/eval_4096',
        'G50':LAB/'gadget_regularization_20261125/refit/eval_4096'}
    comparisons=[]
    for other in ('G100','G50'):
        for n in (0,1,2):
            sides=[]
            pools=[[pool(folders[p]/f'n{n}',s) for s in (0,1)] for p in ('G0',other)]
            count=min(len(rs) for ps in pools for rs in ps)
            count=max((k for k in (16,32,64,128,192,256) if k<=count),default=0)
            if not count:continue
            for s in (0,1):
                a,b=(ps[s][:count] for ps in pools)
                assert all(x['seed']==y['seed'] for x,y in zip(a,b)), 'Not paired seeds'
                sides.append(dict(seat=s,g0=stat([r['controlled'] for r in a]),
                    reference=stat([r['controlled'] for r in b]),
                    difference=stat([x['controlled']-y['controlled'] for x,y in zip(a,b)])))
            benefit=sum(r['difference']['win_percent'] for r in sides)
            half=math.hypot(*(r['difference']['half_pp'] for r in sides))
            comparisons.append(dict(reference=other,prefix=n,n=count,seats=sides,
                gap_reduction_pp=benefit,gap_reduction_ci95=[benefit-half,benefit+half]))
    events=[json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines()]
    checkpoints=[e for e in events if e['stage'] in ('focused_checkpoint','g0_precision','complete','failed')]
    result=dict(utc=utc(),pairs=pairs,g0_attackers=data['g0_attackers'],g0_precision=data['g0_precision'],
        paired_attackers=comparisons,checkpoints=checkpoints,supervisor=read(OUT/'topup_supervisor.json'))
    print(json.dumps(result))


if __name__=='__main__':main()
