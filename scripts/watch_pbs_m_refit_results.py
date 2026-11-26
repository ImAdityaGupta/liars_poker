"""Mirror compact JSON, figures and readable results; no GPU work/downloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md'
DATA=ROOT/'docs/data/pbs_m_refit_20261125.json'
MARKER='\n<!-- M_REFIT_LIVE_RESULTS -->'


def figures(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator,MaxNLocator
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    curve=d.get('curve',[])
    for key,name,color in [('train','Internal training','#3684ca'),('valid','Internal held-out','#14947c'),
        ('frontier_valid','Frontier held-out','#8c54b5'),('replay_valid','Historical held-out','#c48227')]:
        data=[r for r in curve if key in r]
        if data:axes[0].plot([r['step'] for r in data],[r[key]['weighted_rmse'] for r in data],
            marker='o',label=name,color=color)
    axes[0].set(title='Projected M fitting',xlabel='Adam updates',ylabel='Posterior-weighted RMSE (payoff units)')
    if curve:axes[0].legend(fontsize=8)
    for arm,name,color in [('refit','Refitted M','#14947c')]:
        panels=sorted([r for r in d['panels'] if r['arm']==arm],key=lambda r:r['prefix'])
        for s in (0,1):
            rows=[r for r in panels if r['scores'].get(f'P{s+1}') and r['scores'][f'P{s+1}']['ci95']]
            v=[r['scores'][f'P{s+1}'] for r in rows]
            if v:axes[s+1].errorbar([r['prefix'] for r in rows],[a['win_percent'] for a in v],
                yerr=[(a['ci95'][1]-a['ci95'][0])/2 for a in v],fmt='o-',capsize=4,label=name,color=color)
    for s,ax in enumerate(axes[1:]):
        ax.set(title=f'Defender P{s+1}',xlabel='Minimum raises before own D1',ylabel='Defender win rate (%)')
        ax.set_xticks([0,1,2]);ax.axhline(50,ls='--',lw=.8,color='#888')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(which='major',alpha=.25);ax.minorticks_on();ax.grid(which='minor',alpha=.09)
        ax.yaxis.set_major_locator(MaxNLocator(7));ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    fig.suptitle('Frozen overnight teacher → refitted continuation matrix → actual policy scores',fontsize=14)
    folder=ROOT/'docs/experiments/showdown_rank6/figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'2026-11-25_m_refit_results.png',dpi=160);plt.close(fig)


def report(d):
    def cell(v):
        if not v:return 'pending'
        ci=v.get('ci95')
        return f"{v['win_percent']:.3f}%"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '')
    lines=['','## Live refit and policy results','',f"Updated {d['utc']}. Stage: **{d['status'].get('stage','pending')}**.",'',
        '![Fitting and actual policy scores](figures/2026-11-25_m_refit_results.png)','']
    dataset=d.get('dataset',{})
    if dataset:
        lines += [f"Teacher dataset: **{dataset['rows']:,} distinct PBSs**, {dataset['scalar_targets']:,} scalar targets. "
            f"Both saved action-policy hashes match. Maximum target zero-sum discrepancy: {dataset['teacher_zero_sum_max']:.3g}.",'',
            '| Public ply | Reused expanded positions |','|---:|---:|']
        lines += [f'| {p} | {n:,} |' for p,n in dataset['by_ply'].items()]
        lines += ['']
    frontier=d.get('frontier',{})
    if frontier:
        lines += [f"Additional actual-frontier targets: **{frontier.get('rows',frontier.get('completed',0))}**. "
            'These are separately tagged new joint local solves using the frozen original M; '
            'they are not claims of exact deployed handoff values.','']
    audit=d.get('replay_audit',{})
    if audit:lines+=['Historical replay validation: `'+json.dumps(audit,sort_keys=True)+'`.','']
    if d.get('curve'):
        lines += ['### Fitting errors','',
            '| Adam updates | Internal train RMSE | Internal held-out RMSE | Frontier held-out RMSE | Historical held-out RMSE |',
            '|---:|---:|---:|---:|---:|']
        for r in d['curve']:
            vals=[r.get(k,{}).get('weighted_rmse') for k in ('train','valid','frontier_valid','replay_valid')]
            lines.append('| '+str(r['step'])+' | '+' | '.join('pending' if v is None else f'{v:.6f}' for v in vals)+' |')
        lines+=['','All errors use the same dataset within each column. Held-out histories used for checkpoint selection are validation data, not a separate final test set.','']
    fit=d.get('fit',{})
    if fit:lines += [f"Selected refit: **{fit['selected_step']} Adam updates**. "
        f"Internal train/validation {fit['fresh_train']:,}/{fit['fresh_valid']:,}; "
        f"frontier train/validation {fit.get('frontier_train',0)}/{fit.get('frontier_valid',0)}.",'']
    lines += ['### Whole-game scores','',
        'Both seats are shown from the defender’s perspective. Brackets are 95% sampling intervals. '
        'The gap is 100 − P1 win% − P2 win%; these restricted attackers do not certify Nash exploitability.','',
        'Ordinary D1 uses exact opening integration, a fixed CALL baseline at the unresolved frontier, and suffix-only hybrid action controls. '
        'This estimator was selected from the historical pilot, before inspecting refitted-policy precision. '
        'It refreshes at evaluation batch boundaries. Minimum-raise panels retain the original estimator. '
        'The gap CI combines independent seat variances by addition; it is not an average of seat scores.','',
        '| Policy / estimator | Prefix before own D1 | Trajectories P1/P2 | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |',
        '|---|---:|---:|---:|---:|---:|']
    for r in d['panels']+[{**r,'arm':f'Historical {r["opening_updates"]}'} for r in d.get('reference',[])]:
        p=r['scores'];ci=r.get('gap_ci');g=r.get('gap')
        gap='pending' if g is None else f'{g:.3f}'+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else '')
        method='exact opening' if r.get('estimator') else 'action controls'
        lines.append(f"| {r['arm']} / {method} | {r['prefix']} | {p['P1']['n'] if p['P1'] else 0}/{p['P2']['n'] if p['P2'] else 0} | {cell(p['P1'])} | {cell(p['P2'])} | {gap} |")
        if r.get('estimator'):
            lines.append(f"| ↳ unresolved tail observations | | {p['P1']['tail_n']}/{p['P2']['tail_n']} | | | |")
    lines+=['','Only refitted M is being evaluated. The matched-original arm was cancelled at the user\'s request; historical original-M scores remain on the dashboard for comparison. Historical openings used growth warm starts, whereas this refit used a cold solve on the fixed tree.','']
    old=REPORT.read_text(encoding='utf8').split(MARKER)[0]
    tmp=REPORT.with_suffix('.tmp');tmp.write_text(old+MARKER+'\n'.join(lines),encoding='utf8');tmp.replace(REPORT)


def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        folder=ROOT/'artifacts/m_refit_dashboard_20261125';folder.mkdir(exist_ok=True)
        with (folder/'mirror.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.watch_pbs_m_refit_results'],cwd=ROOT,
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(json.dumps(dict(pid=child.pid)));return
    lastplot=0
    while True:
        try:
            with urlopen('http://localhost:18113/api/refit',timeout=20) as f:d=json.load(f)
            DATA.parent.mkdir(exist_ok=True);tmp=DATA.with_suffix('.tmp')
            tmp.write_text(json.dumps(d,indent=2),encoding='utf8');tmp.replace(DATA)
            done=d['status'].get('stage') in ('complete','failed')
            if a.once or done or time.monotonic()-lastplot>240:
                figures(d);lastplot=time.monotonic()
            report(d)
            print(json.dumps(d['status']),flush=True)
            if a.once or done:return
        except (OSError,ValueError,KeyError) as error:
            print(type(error).__name__+': '+str(error),flush=True)
            if a.once:raise
        time.sleep(45)


if __name__=='__main__':main()
