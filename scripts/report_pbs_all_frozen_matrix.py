"""Consolidate archived and live balanced scores, without running any games.

Only complete, reported sampling blocks enter the figure. Reversed cells are
complements; duplicate historical cells are verified, never counted twice.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'docs/experiments/showdown_rank6/2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md'
LIVE=ROOT/'docs/data/pbs_frozen_matrix_20261126.json'
OUT=ROOT/'docs/experiments/showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md'
FIG=ROOT/'docs/figures/pbs_all_frozen_matrix_20261126'
DATA=ROOT/'docs/data/pbs_all_frozen_matrix_20261126.json'
SIX=ROOT/'docs/data/pbs_six_matrix_extension_20261201.json'
STATE=ROOT/'artifacts/frozen_matrix_20261126/consolidated_plot'
ORDER=['H074','H152','A011','L030','B005','CALL4','HALF0','N006','C2','C4','G100','G50','G0','2x2_50','S6-2580','S6-4685']
CELL=re.compile(r'([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]')


def archived():
    # Read constants as data, without importing the old GPU experiment runner.
    source=ROOT/'scripts/report_pbs_matrix_extension.py'
    tree=ast.parse(source.read_text(encoding='utf8'))
    constants=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='HISTORICAL' for t in n.targets))
    rows=[dict(left=a,right=b,win=v,ci=[lo,hi],source='13 November',n=None)
          for a,b,v,lo,hi in constants]
    body=OLD.read_text(encoding='utf8').split('## Existing candidate seat scores',1)[1].split('\n## ',1)[0]
    extension=[]
    for line in body.splitlines():
        cells=[s.strip() for s in line.strip().strip('|').split('|')]
        if len(cells)!=7 or cells[0] not in ('CALL4','HALF0','N006'):continue
        match=CELL.fullmatch(cells[4]);assert match,line
        v,lo,hi=map(float,match.groups())
        assert cells[6]=='fresh' and int(cells[5])==128,line
        extension.append(dict(left=cells[0],right=cells[1],win=v,ci=[lo,hi],
                              source='16–17 November',n=int(cells[5])))
    assert len(rows)==10 and len(extension)==10
    return rows+extension


def collect(live):
    rows=archived();keys={frozenset((r['left'],r['right'])):r for r in rows}
    assert len(keys)==len(rows)
    for p in live['pairs']:
        if not p.get('scores') or not p.get('scored_per_seat'):continue
        key=frozenset((p['left'],p['right']))
        v=p['balanced'];lo,hi=p['ci95']
        if key in keys:
            old=keys[key]
            if old['left']!=p['left']:v,lo,hi=100-v,100-hi,100-lo
            assert max(abs(x-y) for x,y in zip((v,lo,hi),(old['win'],*old['ci'])))<1e-5
            continue
        row=dict(left=p['left'],right=p['right'],win=v,ci=[lo,hi],
                 n=p['scored_per_seat'],source=p.get('source','26 November'),allocation=p.get('allocation'))
        keys[key]=row;rows.append(row)
    if SIX.exists():
        extra=json.loads(SIX.read_text(encoding='utf8'))
        for row in extra['pairs']:
            key=frozenset((row['left'],row['right']))
            assert key not in keys, 'Six-ply snapshots must remain separate policies'
            keys[key]=row;rows.append(row)
    assert all(r['left'] in ORDER and r['right'] in ORDER and r['left']!=r['right'] for r in rows)
    cells={}
    for r in rows:
        cells[r['left'],r['right']]=r
        cells[r['right'],r['left']]=dict(r,left=r['right'],right=r['left'],
            win=100-r['win'],ci=[100-r['ci'][1],100-r['ci'][0]])
    return rows,cells


def atomic_text(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(text,encoding='utf8');temp.replace(path)


def render(force=False):
    live=json.loads(LIVE.read_text(encoding='utf8'));rows,cells=collect(live)
    if SIX.exists():live['utc']=max(live['utc'],json.loads(SIX.read_text())['utc'])
    signature=hashlib.sha256(json.dumps(dict(order=ORDER,rows=rows),sort_keys=True).encode()).hexdigest()
    receipt=STATE/'render.json'
    prior=json.loads(receipt.read_text()) if receipt.exists() else {}
    if not force and prior.get('signature')==signature and OUT.exists() and FIG.with_suffix('.png').exists():return False
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n=len(ORDER);values=np.full((n,n),np.nan)
    for (a,b),r in cells.items():values[ORDER.index(a),ORDER.index(b)]=r['win']
    fig,ax=plt.subplots(figsize=(21,19.5),facecolor='white')
    cmap=plt.get_cmap('RdBu').copy();cmap.set_bad('#f1f3f5')
    image=ax.imshow(values,cmap=cmap,vmin=46,vmax=54)
    for i in range(n):
        ax.add_patch(Rectangle((i-.5,i-.5),1,1,color='#e1e5ea',zorder=2))
        ax.text(i,i,'—',ha='center',va='center',color='#8b949f',fontsize=12)
    for (a,b),r in cells.items():
        v=r['win'];lo,hi=r['ci'];j=ORDER.index(b);i=ORDER.index(a)
        color='white' if abs(v-50)>2.7 else '#152632'
        ax.text(j,i-.12,f'{v:.2f}%',ha='center',va='center',fontsize=10.5,
                fontweight='semibold',color=color)
        ax.text(j,i+.15,f'[{lo:.2f}, {hi:.2f}]',ha='center',va='center',fontsize=8.1,color=color)
    ax.set_xticks(range(n),ORDER);ax.set_yticks(range(n),ORDER)
    ax.tick_params(axis='both',labelsize=11,length=0,pad=9)
    ax.tick_params(axis='x',labeltop=True,top=False)
    for tick in [*ax.get_xticklabels(),*ax.get_yticklabels()]:
        if tick.get_text() in ORDER[:3]:tick.set_fontweight('bold')
    ax.set_xticks(np.arange(-.5,n,1),minor=True);ax.set_yticks(np.arange(-.5,n,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.8);ax.tick_params(which='minor',length=0)
    for edge in (2.5,7.5):
        ax.axvline(edge,color='#8090a0',linewidth=1.2);ax.axhline(edge,color='#8090a0',linewidth=1.2)
    ax.set_xlabel('Opponent (column)',fontsize=12,labelpad=12)
    ax.set_ylabel('Policy being scored (row)',fontsize=12,labelpad=12)
    stamp=live['utc'].replace('T',' ').replace('Z',' UTC')
    fig.suptitle('5v5 · all frozen policies',fontsize=22,fontweight='semibold',y=.972)
    fig.text(.5,.943,'Row win rate averaged equally across P1 and P2 · nominal 95% confidence intervals',
             ha='center',fontsize=12,color='#3f5060')
    fig.text(.5,.922,f'{len(rows)} measured pairings · current scores as of {stamp}',
             ha='center',fontsize=10,color='#566575')
    bar=fig.colorbar(image,ax=ax,shrink=.66,pad=.025,fraction=.035)
    bar.set_label('Balanced win rate (%)',fontsize=11);bar.set_ticks(range(46,55))
    fig.subplots_adjust(left=.09,right=.95,bottom=.09,top=.88)
    g0_note='G0: queued. ' if not any('G0' in (r['left'],r['right']) for r in rows) else ''
    fig.text(.09,.045,'Gray cells: no head-to-head result. Diagonal: not scored. '+g0_note+
             'Blue >50%; red <50%; color is not a significance test.',fontsize=10,color='#435364')
    fig.text(.09,.027,'Historical scores are retained; new scores use complete sampling blocks. '
             'Reverse cells are complements. These are not exploitability estimates.',fontsize=10,color='#435364')
    FIG.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('.png','.svg'):
        dest=FIG.with_suffix(ext);tmp=dest.with_suffix(ext+'.tmp')
        fig.savefig(tmp,format=ext[1:],dpi=180,facecolor='white');tmp.replace(dest)
    plt.close(fig)
    content=['# 5v5: consolidated frozen-policy matrix','',
        'All eight policies from the November 16 matrix, plus C2, C4, G100, G50, G0, **2x2_50**, '
        'and the two distinct saved six-ply averages **S6-2580 / S6-4685**. '
        '**H074, H152 and A011 are the first three rows and columns.**','',
        f'Updated from the current evaluation feed at **{stamp}**. '
        'The plot refreshes locally when a complete new score block is published; it launches no evaluations.','',
        '[Full-size PNG](../../figures/pbs_all_frozen_matrix_20261126.png) · '
        '[Zoomable SVG](../../figures/pbs_all_frozen_matrix_20261126.svg)','',
        '![All frozen policies: balanced head-to-head wins with 95% confidence intervals](../../figures/pbs_all_frozen_matrix_20261126.png)','',
        '## Reading the matrix','',
        '- Each cell is the **row policy’s balanced win percentage**, averaging its P1 and P2 scores equally.',
        '- Brackets contain nominal 95% confidence intervals. Gray cells have no result; '
        'nothing is inferred through a common opponent. The diagonal is unscored.',
        '- Reverse cells are complements, not independent observations. Colors show the estimate, not significance.',
        '- Older and newer campaigns have different sampling budgets and scoring controls. '
        'Each retains its own reported interval; shared historical cells are included once. '
        'Historical values retain the source reports’ numerical precision.',
        '- 2x2_50 is the new continuation-game candidate. Completed H152/G50/G100/G0/A011 cohorts are included as they arrive; queued cells remain blank until scored. C2 is retained historically but receives no more games.',
        '- This is a comparison of complete frozen agents with different compute budgets, **not exploitability**.','',
        '- S6-4685 cells are provisional until the scheduled 128 residual paths per seat finish. '
        'Each seat uses its completed contiguous IID prefix; counts can differ during top-ups. Missing cells remain blank. '
        'Exact-prefix sampling counts are not comparable to ordinary full-game counts.',
        '- Own-D1 and min-raise-D1 results stay in their experiment report: each attacker depends '
        'on its target, so it is not a single fixed opponent column.','',
        '## Policy keys','',
        '| ID | Policy |','|---|---|',
        '| H074 / H152 | Hybrid policies at 74k / 152k training updates |',
        '| A011 / L030 / B005 | Frozen earlier neural-search agents at their canonical deployed budgets |',
        '| CALL4 | CALL-only leaves, four-ply blocks, 512 updates |',
        '| HALF0 | Half-mixture leaves, no neural correction |',
        '| N006 | Dense-data half-mixture learner, frozen fit 6 |',
        '| C2 | Uniform four-ply opening, 4,096 updates; original M |',
        '| C4 | C2 plus 1M opening edges |',
        '| G100 | Refitted M, 3.12M-edge / 4,096-update opening; original later gadget |',
        '| G50 / G0 | Same opening/M as G100; later gadget weights 0.5 / 0 |',
        '| 2x2_50 | Richer 2-by-2 continuation game fitted on512 PBS/claim; 3,121,387-edge opening at8,192 updates; later64k extra edges/1,024 updates; G50 handoffs |',
        '| S6-2580 | Uniform six-ply + 10M selected edges (164,617,244 total); update 2,580; played average 2,263–2,580 (318 updates); original 2×2 matrices, G50 |',
        '| S6-4685 | Same fixed tree/matrices and later solver; update 4,685; played average 2,263–4,685 (2,423 updates). Not pooled with S6-2580 |','',
        'G100 is **not** the separate original-M 8,192-update policy. C1/C3/C5 and that '
        'original-M policy have attacker studies, but no head-to-head cells in these source matrices.','',
        '## Sources and live details','',
        '- [13 November canonical policies and historical comparisons](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md).',
        '- [16–17 November baseline/neural extension](2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md).',
        '- [26 November current matrix, seat-specific results and queue](2026-11-26_01-00-00_frozen_policy_matchup_matrices.md).',
        '- [27 November 2x2_50 construction and evaluation](2026-11-27_04-40-00_final_continuation_g50_candidate.md).',
        '- [1 December early six-ply snapshot and refitting study](2026-12-01_03-45-00_six_ply_frontier_refitting.md).',
        '- [1 December current six-ply average evaluation](2026-12-01_18-30-00_current_six_ply_closeout_evaluation.md).',
        '- [Machine-readable consolidated scores](../../data/pbs_all_frozen_matrix_20261126.json).','',
        '## Numerical matrix','',
        'Win % [95% CI]. `·` = no result; `—` = diagonal.','',
        '| Row / column | '+' | '.join(ORDER)+' |','|---|'+'---|'*n]
    for a in ORDER:
        text=[]
        for b in ORDER:
            r=cells.get((a,b))
            text.append('—' if a==b else '·' if r is None else
                        f"{r['win']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
        content.append('| '+a+' | '+' | '.join(text)+' |')
    content+=['','## Six-ply additions: seat scores and progress','',
        'All entries below are the six-ply policy’s win percentages [95% CI]. '
        'The balanced cells above average these two seats equally.','',
        '| Policy | Opponent | As P1 | As P2 | Residual paths / seat | Status |',
        '|---|---|---|---|---:|---|']
    for r in rows:
        if not r['left'].startswith('S6-'):continue
        seat_text=[f"{s['win_percent']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]" for s in r['seats']]
        content.append(f"| {r['left']} | {r['right']} | {seat_text[0]} | {seat_text[1]} | {r['n']} | {r['status']} |")
    content+=['','Refresh using `.venv/Scripts/python.exe -m scripts.refresh_six_matrix`; '
              'add `--follow` to update during the remaining closeout evaluation. No games are launched.']
    atomic_text(OUT,'\n'.join(content)+'\n')
    atomic_text(DATA,json.dumps(dict(utc=live['utc'],order=ORDER,pairs=rows),indent=2))
    atomic_text(receipt,json.dumps(dict(signature=signature,utc=live['utc'],pairs=len(rows),pid=os.getpid())))
    print(json.dumps(dict(updated=live['utc'],pairs=len(rows),plot=str(FIG))),flush=True)
    return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true')
    p.add_argument('--launch',action='store_true');p.add_argument('--force',action='store_true');a=p.parse_args()
    STATE.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (STATE/'watch.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.report_pbs_all_frozen_matrix','--watch'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        atomic_text(STATE/'worker.json',json.dumps(dict(pid=child.pid)))
        print(child.pid);return
    while True:
        try:render(force=a.force)
        except (OSError,ValueError) as e:
            if not a.watch:raise
            print(str(e),flush=True)
        if not a.watch:break
        time.sleep(45)


if __name__=='__main__':main()
