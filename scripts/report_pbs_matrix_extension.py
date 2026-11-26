"""Regenerate a compact matrix, individual seat CIs and static figure."""
import json
from pathlib import Path
from scripts.pbs_matrix_extension import ROOT, REPORT

# Completed cells from the 13 November report, first named policy's balanced %.
HISTORICAL = [
 ('L030','H074',50.616,50.394,50.838), ('A011','H074',50.756,50.553,50.959),
 ('A011','H152',50.701,50.473,50.930), ('H074','H152',49.729,49.661,49.797),
 ('L030','H152',50.274,50.074,50.474), ('A011','L030',50.104,49.803,50.405),
 ('A011','B005',50.400,50.055,50.745), ('B005','H074',50.805,50.512,51.098),
 ('B005','H152',50.252,49.970,50.533), ('B005','L030',49.851,49.489,50.213)]
ORDER = ['H074','H152','L030','A011','B005','CALL4','HALF0','N006']


def render(results, status=None, plot=False):
    cells = {}
    def add(a,b,v,lo,hi,suffix=''):
        cells[a,b]=(v,lo,hi,suffix);cells[b,a]=(100-v,100-hi,100-lo,suffix)
    for a,b,v,lo,hi in HISTORICAL:add(a,b,v,lo,hi,'h')
    for row in results:
        s=row['summary'];add(row['agent'],row['opponent'],s['balanced'],*s['balanced_ci95'],
            'old' if row.get('previous') else ('p' if not row.get('complete',True) else ''))
    status=status or {}
    description=str(status.get('kind','queued'))+((' / '+status['job']) if status.get('job') else '')
    lines=['# 5v5: simple baselines and neural half-mixture against the strategy panel','',
        '**Status:** '+description+'. Training is paused with a resumable checkpoint.', '',
        '## Policies and scope','',
        '| ID | Frozen policy | Online search |','|---|---|---|',
        '| CALL4 | Immediate-CALL leaf baseline; no network | 4-ply whole blocks, 512 updates |',
        '| HALF0 | Current-belief half CALL / half best-action-then-CALL; zero neural correction | 4-ply opening, 2-ply middle, 4 at <=20 remaining raises; terminal at <=12; 512 updates |',
        '| N006 | Dense-data learner fit 6, frozen before this campaign | Same solver/depth/512-update schedule as HALF0 |',
        '| H074 / H152 | Published hybrid policies at 74k / 152k training updates | Saved tables + neural suffix; no online solve |',
        '| L030 / A011 / B005 | Canonical earlier search agents | Original 4096 / scheduled 4096-2048-512 settings; see historical report |','',
        'HALF0 is the **current-belief** zero-correction policy, not the earlier average-exact half-mixture. '
        'CALL4 differs in search horizon as well as leaf values. Each agent retains its whole sampled block; '
        'there is no restart on its second decision inside a four-ply block. Historical archived solver modules '
        'are namespace-isolated; unarchived dependencies and source hashes are recorded in the manifest.', '',
        '## Evaluation plan','',
        '- 128 independent public trajectories **per seat and matchup**, compatible hands integrated exactly.',
        '- All three new candidates against both cheap hybrid opponents, sharing each opening solve across those opponents.',
        '- Then N006 vs HALF0, followed by N006, HALF0 and CALL4 vs A011. No full all-pairs rebuild.',
        '- Independent 4096-rollout hybrid controls, coefficient fixed at one before scoring. Raw scores retained. '
        'Controls are for scoring only, never supplied to either playing agent.',
        '- Private linear iterate draws and separate belief states for both search players. '
        'Original budgets retained: this is a comparison of the specified agents, not equal-compute search.',
        '- Both seats and their 50:50 mean are reported. 95% normal CIs use trajectories as independent samples. '
        'No best responder is involved; these are **not exploitability estimates**.', '',
        '## Updated matrix','',
        'Cells are **row policy balanced win % [95% CI]** against the column policy. '
        '`h` = historical 13 November result; `old` = previously scored candidate result pending fresh replacement; '
        '`p` = incomplete pool. Blank cells have not been scheduled or scored. Reverse cells are complements, not extra games.','',
        '| Row vs column | '+' | '.join(ORDER)+' |','|---|'+'---|'*len(ORDER)]
    for a in ORDER:
        row=[]
        for b in ORDER:
            if a==b:row.append('—')
            elif (a,b) not in cells:row.append('·')
            else:
                v,lo,hi,s=cells[a,b];row.append(f'{v:.2f} [{lo:.2f}, {hi:.2f}]'+(f' {s}' if s else ''))
        lines.append('| '+a+' | '+' | '.join(row)+' |')
    lines += ['', '## Candidate seat scores','', '| Candidate | Opponent | P1 win % [95% CI] | P2 win % [95% CI] | Balanced % [95% CI] | N / seat | Source |', '|---|---|---|---|---|---|---|']
    for r in results:
        s=r['summary'];v=s['per_seat'];ci=s['seat_ci95'];b=s['balanced_ci95']
        lines.append(f'| {r["agent"]} | {r["opponent"]} | {v[0]:.3f} [{ci[0][0]:.3f}, {ci[0][1]:.3f}] | '
            f'{v[1]:.3f} [{ci[1][0]:.3f}, {ci[1][1]:.3f}] | {s["balanced"]:.3f} [{b[0]:.3f}, {b[1]:.3f}] | '
            f'{s["trajectories_per_seat"]} | {"previous" if r.get("previous") else "fresh"} |')
    lines += ['', '## Artifacts and interpretation','',
        '`artifacts/pbs_matrix_extension_20261116/`: frozen model, manifest, per-trajectory raw/control scores, '
        'partial pools, results, event log and status. Learner checkpoint remains in `artifacts/pbs_dense_data_20261116/`.', '',
        'Historical reference: [13 November matrix](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md). '
        'The initial table reuses the already-scored CALL4/H152, N006/H152 and HALF0/H152 pools explicitly; fresh planned pools replace those entries '
        'without selecting on score. The older raw pools remain saved. New search-vs-search cells are the main test of whether '
        'hybrid-only rankings generalize. Differences between candidate scores against a common opponent are not direct head-to-head results.', '']
    if (ROOT/'notes.md').exists():lines += ['## Execution notes','',(ROOT/'notes.md').read_text(),'']
    if plot or Path('docs/figures/pbs_matrix_extension_20261116.png').exists():
        lines += ['![Balanced head-to-head matrix](../../figures/pbs_matrix_extension_20261116.png)','']
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    temp=REPORT.with_suffix('.tmp');temp.write_text('\n'.join(lines),encoding='utf8');temp.replace(REPORT)
    if plot:
        import numpy as np
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        values=np.full((len(ORDER),len(ORDER)),np.nan)
        for (a,b),(v,*_) in cells.items():values[ORDER.index(a),ORDER.index(b)]=v
        fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(values,cmap='RdBu',vmin=46,vmax=54)
        ax.set_xticks(range(len(ORDER)),ORDER);ax.set_yticks(range(len(ORDER)),ORDER)
        ax.set_xlabel('Opponent');ax.set_ylabel('Policy being scored')
        for (a,b),(v,lo,hi,s) in cells.items():
            ax.text(ORDER.index(b),ORDER.index(a),f'{v:.2f}%\n[{lo:.2f}, {hi:.2f}]'+(f'\n{s}' if s else ''),
                ha='center',va='center',fontsize=8,color='white' if abs(v-50)>2.5 else '#14232f')
        ax.set_title('5v5 frozen policy matrix\nBalanced win rates; 95% confidence intervals; missing cells untested',pad=20)
        fig.colorbar(im,ax=ax,label='Balanced win rate (%)',shrink=.7);fig.tight_layout()
        fig.savefig('docs/figures/pbs_matrix_extension_20261116.png',dpi=160);plt.close(fig)
