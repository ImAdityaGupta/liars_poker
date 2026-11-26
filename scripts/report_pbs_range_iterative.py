"""Small local evidence/report mirror for the finite iterative-range study."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/range_iterative_20261123'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-23_14-00-00_iterative_range_continuations.md'
VALIDATION=ROOT/'artifacts/pbs_sog_learning_lab_20261121/range_iterative_20261123/workspace_validation.json'
START='<!-- iterative-live:start -->';END='<!-- iterative-live:end -->'


def refresh():
    with urllib.request.urlopen('http://localhost:18813/api/state',timeout=20) as f:data=json.load(f)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'dashboard_evidence.json').write_text(json.dumps(data,indent=2))
    rows=data['study']['results'];candidate=next((r for r in rows if r['name']=='range_iter128_4k'),None)
    now=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    lines=[START,'','## Live whole-game test','',f'Updated {now}.','',
           'Each policy faces its own D1 attacker. Individual seat wins and the combined '
           'gap include 95% sampling intervals. A partial panel is provisional.','',
           '| Policy | N per seat (P1 / P2) | P1 win [95% CI] | P2 win [95% CI] | D1 gap, pp [95% CI] |',
           '|---|---:|---:|---:|---:|']
    names=['projected4k','projected64k','projected256k','nov10_exact','range_backward1_4k','range_iter128_4k']
    def cell(score):
        if not score:return 'Pending'
        ci=score.get('ci95')
        return f"{score['win_percent']:.3f}%"+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ' [CI pending]')
    for name in names:
        r=next((v for v in rows if v['name']==name),None)
        if not r:
            if name==names[-1]:lines.append('| Iterative ranges, 128 inner updates | 0 / 0 | Pending | Pending | Pending |')
            continue
        scores=r['scores'];a,b=scores.get('P1'),scores.get('P2');ci=r.get('gap_ci')
        gap='Pending' if r['gap'] is None else f"{r['gap']:.3f}"+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ' [CI pending]')
        lines.append(f"| {r['label']} | {a['n'] if a else 0} / {b['n'] if b else 0} | {cell(a)} | {cell(b)} | {gap} |")
    status=data['study']['status'] if data['study']['name']=='range_iterative_20261123' else {}
    if status:
        progress=f"; {status['completed']:,}/{status['requested']:,}" if 'completed' in status and 'requested' in status else ''
        lines+=['',f"Latest saved study event: **{status['stage']}**{progress}, {status.get('utc','')}."]
    active_here=data['study']['name']=='range_iterative_20261123' and data['study'].get('active')
    note=('Original learner is resumed by the finite-study supervisor after scoring.' if active_here else
          'Range scoring is paused. The dashboard retains these partial scores alongside the later CALL/M mechanism tests.')
    lines+=['','[Live dashboard](http://localhost:18813). '+note,'',END]
    current=REPORT.read_text(encoding='utf-8')
    if START in current:
        current=current[:current.index(START)]+'\n'.join(lines)+current[current.index(END)+len(END):]
    else:current+='\n\n'+'\n'.join(lines)+'\n'
    temp=REPORT.with_suffix('.md.tmp');temp.write_text(current,encoding='utf-8');temp.replace(REPORT)
    return bool(candidate and all(candidate['scores'].get(s) and candidate['scores'][s]['n']>=128 for s in ('P1','P2')))


def plot_validation():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values=json.loads(VALIDATION.read_text())['results']
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    colors=['#1d4e89','#268b8e','#4d9367','#b27d26','#9560a5']
    for r,col in zip(values,colors):
        xx=[v['updates'] for v in r['curves']]
        label=f"Claim {r['start']} bucket"
        axes[0].plot(xx,[max(v['one_node_gain_win_pp']) for v in r['curves']],'-o',color=col,label=label)
        axes[1].plot(xx,[1000*v['seconds_per_PBS'] for v in r['curves']],'-o',color=col,label=label)
    for ax in axes:
        ax.set_xscale('log',base=2);ax.set_xticks([32,64,128,256],labels=['32','64','128','256'])
        ax.set_yscale('log');ax.grid(which='major',color='#cdd7df');ax.grid(which='minor',color='#edf1f4')
        ax.set_xlabel('Inner regret updates per independent PBS')
        ax.spines[['top','right']].set_visible(False)
        ax.axvline(128,color='#485765',ls='--',lw=1)
    axes[0].set_ylabel('Largest one-node deviation gain (win-rate pp)')
    axes[1].set_ylabel('GPU milliseconds per PBS')
    axes[0].set_title('Local convergence; not whole-game exploitability')
    axes[1].set_title('Full service, including reset and final exact payoff')
    axes[1].legend(fontsize=8)
    fig.suptitle('Independent range-conditioned compact games · four sampled PBSs per bucket',fontsize=12)
    target=ROOT/'docs/figures/pbs_iterative_ranges_20261123.png';fig.savefig(target,dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch-hours',type=float,default=0)
    p.add_argument('--interval',type=float,default=120);p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'report.log').open('a') as f,(OUT/'report.err').open('a') as e:
            q=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],
                cwd=ROOT,stdout=f,stderr=e,stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(json.dumps(dict(pid=q.pid)));sys.exit(0)
    plot_validation();deadline=time.monotonic()+a.watch_hours*3600
    while True:
        try:
            done=refresh();print(datetime.now(timezone.utc).isoformat(), 'complete' if done else 'updated',flush=True)
            if done:break
        except Exception as e:print(type(e).__name__,str(e),flush=True)
        if time.monotonic()>=deadline:break
        time.sleep(min(a.interval,max(0,deadline-time.monotonic())))
