"""Publish saved six-ply matchup results; never launch or change GPU work."""
import argparse
import json
import math
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

from scripts.report_pbs_all_frozen_matrix import ROOT, SIX, atomic_text, render

LOCAL=ROOT/'artifacts/pbs_six_closeout_20261201'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-12-01_18-30-00_current_six_ply_closeout_evaluation.md'
START='<!-- closeout-current-scores:start -->'
END='<!-- closeout-current-scores:end -->'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def snapshot():
    # Prefer the final verified laptop backup once available.
    if (LOCAL/'backup_verified.json').exists():
        config=read(LOCAL/'frozen_policy.json')
        rows=[]
        for panel,target in config['panels'].items():
            scores=[read(LOCAL/f'reports/exact/current/{panel}/p{s}/score.json') for s in (0,1)]
            rows.append(dict(panel=panel,target=target,scores=scores))
        return dict(utc=read(LOCAL/'finish_status.json')['utc'],frozen=config,results=rows,
                    queue=dict(stage='completed_and_backed_up'))
    try:
        with urlopen('http://127.0.0.1:18115/api',timeout=5) as response:
            current=json.load(response)
        atomic_text(LOCAL/'live_review.json',json.dumps(current,indent=2))
        return current
    except (URLError,TimeoutError,OSError):
        return read(LOCAL/'live_review.json')


def balanced(seats):
    mean=sum(s['win_percent'] for s in seats)/2
    half=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in seats])/2
    return mean,[mean-half,mean+half]


def refresh():
    old=read(ROOT/'docs/data/showdown55_six_ply_review_20261201.json')
    current=snapshot()
    assert current['frozen']['update']==4685 and current['frozen']['tag']=='six4685'
    previous=read(SIX) if SIX.exists() else dict(pairs=[])
    pairs={r['right']:r for r in previous['pairs'] if r['left']=='S6-4685'}
    if 'H152' not in pairs:
        pilot=read(LOCAL/'h152_completed_pilot.json');win,ci=balanced(pilot['scores'])
        pairs['H152']=dict(left='S6-4685',right='H152',win=win,ci=ci,n=32,
            seats=pilot['scores'],source=pilot['source'],status='provisional (target 128/seat)')
    historical=[]
    for panel in ('H152','2x2_50'):
        p=old['panels']['p6/'+panel]
        historical.append(dict(left='S6-2580',right=panel,
            win=p['balanced_win_percent'],ci=p['balanced_ci95'],n=p['seats'][0]['n'],
            seats=p['seats'],source='1 December source2580 exact-prefix evaluation',status='complete'))
    for panel in current['results']:
        name=panel['panel'];seats=panel['scores']
        if name not in ('H152','2x2_50'):continue
        # Each seat uses its completed contiguous IID prefix. The two seats
        # may be at different sizes; balanced() propagates their separate CIs.
        if not all('ci95' in s and s.get('n',0)>=32 for s in seats):continue
        counts=[s['n'] for s in seats]
        if any(n%8 for n in counts):continue
        n=counts[0] if counts[0]==counts[1] else ' / '.join(map(str,counts))
        assert all(s['policy']=='six4685' for s in seats)
        win,ci=balanced(seats)
        pairs[name]=dict(left='S6-4685',right=name,win=win,ci=ci,n=n,seats=seats,
            source='1 December source4685 exact-prefix evaluation',
            status='complete' if counts==[panel['target']]*2 else f'provisional (target {panel["target"]}/seat)')
    # G0 is evaluated beside each retained source rather than migrating the
    # large checkpoint. Both managers publish compact local previews/backups.
    for instance,tag,label in ((63261329,'six2580','S6-2580'),(63415361,'six4685','S6-4685')):
        folder=ROOT/f'artifacts/pbs_six_g0_20261201/{instance}'
        retained=next((r for r in previous['pairs'] if r['left']==label and r['right']=='G0'),None)
        if (folder/'backup_verified.json').exists():
            seats=[read(folder/f'reports/exact/{tag}/G0/p{s}/score.json') for s in (0,1)]
        elif (folder/'score_preview.json').exists():seats=read(folder/'score_preview.json')['scores']
        else:seats=[]
        if len(seats)==2 and all(s and 'ci95' in s and s.get('n',0)>=32 and s['n']%8==0 for s in seats):
            win,ci=balanced(seats);counts=[s['n'] for s in seats]
            retained=dict(left=label,right='G0',win=win,ci=ci,seats=seats,
                n=counts[0] if counts[0]==counts[1] else ' / '.join(map(str,counts)),
                source='1 December G0 extension; original frozen 2x2 matrices',
                status='complete' if counts==[128,128] else 'provisional (target 128/seat)')
        if retained:
            if label=='S6-2580':historical.append(retained)
            else:pairs['G0']=retained
    duel=ROOT/'artifacts/pbs_six_duel_20261201'
    if (duel/'score_preview.json').exists():
        duel_data=read(duel/'score_preview.json');seats=duel_data['scores']
        if len(seats)==2 and all(s and 'ci95' in s and s.get('n',0)>=32 for s in seats):
            win,ci=balanced(seats);counts=[s['n'] for s in seats]
            pairs['S6-2580']=dict(left='S6-4685',right='S6-2580',win=win,ci=ci,seats=seats,
                n=counts[0] if counts[0]==counts[1] else ' / '.join(map(str,counts)),
                source='2 December direct saved-average comparison; exact prefix plus fixed controls',
                status='complete' if counts==[128,128] else 'provisional (target128/seat)')
    for instance,tag,label in ((63261329,'six2580','S6-2580'),(63415361,'six4685','S6-4685')):
        folder=ROOT/f'artifacts/pbs_six_gadgets_20261202/{instance}'
        preview=read(folder/'score_preview.json') if (folder/'score_preview.json').exists() else {'panels':[]}
        for panel in ('G50','G100'):
            retained=next((r for r in previous['pairs'] if r['left']==label and r['right']==panel),None)
            live=next((r for r in preview['panels'] if r['panel']==panel),None)
            seats=live['scores'] if live else []
            if len(seats)==2 and all(s and s.get('ci95') and s.get('n',0)>=32 for s in seats):
                win,ci=balanced(seats);counts=[s['n'] for s in seats]
                retained=dict(left=label,right=panel,win=win,ci=ci,seats=seats,
                    n=counts[0] if counts[0]==counts[1] else ' / '.join(map(str,counts)),
                    source='2 December historical gadget comparison; exact prefix plus fixed controls',
                    status='complete' if counts==[128,128] else 'provisional (target128/seat)')
            if retained:
                if label=='S6-2580':historical.append(retained)
                else:pairs[panel]=retained
    extension=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pairs=historical+list(pairs.values()),
        note='Different saved averages remain distinct policies; no pooling, no inferred cells.')
    atomic_text(SIX,json.dumps(extension,indent=2))
    render()

    lines=[START,'## Latest evaluation scores','',f"Read at **{current['utc']}**; queue stage: `{current['queue']['stage']}`.",'',
        'Win percentages for S6-4685, with nominal 95% sampling intervals. '
        'Each seat uses its completed contiguous IID prefix; counts can differ during top-ups. Fixed-opponent '
        'cells are also in the [consolidated matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md).','',
        '| Opponent | P1 | P2 | Balanced | Residual paths / seat |',
        '|---|---|---|---|---:|']
    for panel in current['results']:
        seats=pairs[panel['panel']]['seats'] if panel['panel'] in pairs else panel['scores']
        if not all('ci95' in s and s.get('n',0)>=32 for s in seats):continue
        counts=[s['n'] for s in seats]
        if any(n%8 for n in counts):continue
        n=counts[0] if counts[0]==counts[1] else ' / '.join(map(str,counts))
        win,ci=balanced(seats)
        fmt=lambda v,b:f'{v:.3f} [{b[0]:.3f}, {b[1]:.3f}]'
        a,b=[fmt(s['win_percent'],s['ci95']) for s in seats]
        lines.append(f"| {panel['panel']} | {a} | {b} | {fmt(win,ci)} | {n} (target {panel['target']}) |")
    lines+=['','The N0 and N2 attackers are target-specific and therefore do not enter '
            'the fixed-opponent matrix. Positive balanced scores against them do not '
            'establish low true exploitability. The N2 seat asymmetry matters: a '
            'strong P1 result must not conceal a weaker P2 result.',END]
    body=REPORT.read_text(encoding='utf8');block='\n'.join(lines)
    if START in body:
        before,remainder=body.split(START,1);_,after=remainder.split(END,1)
        body=before+block+after
    else:body+='\n'+block+'\n'
    atomic_text(REPORT,body)
    print(json.dumps(dict(utc=current['utc'],stage=current['queue']['stage'],
                         matchups={k:r['n'] for k,r in pairs.items()})),flush=True)


def main():
    # Two independent VM observers share this publisher on the laptop.
    import msvcrt
    lock=(LOCAL/'matrix_publish.lock').open('a+b');lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:return
    parser=argparse.ArgumentParser();parser.add_argument('--follow',action='store_true');args=parser.parse_args()
    deadline=time.monotonic()+13*3600
    while True:
        refresh()
        g0=ROOT/'artifacts/pbs_six_g0_20261201'
        g0_done=not g0.exists() or all((g0/str(i)/'backup_verified.json').exists() or
            ((g0/str(i)/'status.json').exists() and read(g0/str(i)/'status.json')['stage']=='failed')
            for i in (63261329,63415361))
        if not args.follow or ((LOCAL/'backup_verified.json').exists() and g0_done) or time.monotonic()>deadline:return
        time.sleep(45)


if __name__=='__main__':main()
