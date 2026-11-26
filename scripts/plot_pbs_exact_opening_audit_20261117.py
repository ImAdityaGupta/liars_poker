"""Compact figure from small JSON summaries; no checkpoints or tensors loaded."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator,MultipleLocator,ScalarFormatter

ROOT=Path('artifacts/pbs_opening_audit_20261117')
bundle_path=Path('docs/data/pbs_exact_opening_audit_20261117.json')
bundle=json.loads(bundle_path.read_text())['results'] if bundle_path.exists() else {}
read=lambda name:bundle[name] if name in bundle else json.loads((ROOT/name).read_text())
exists=lambda name:name in bundle or (ROOT/name).exists()
n=read('results.json');hybrid=read('hybrid152k_results.json')
budget=read('opening_budget.json');call=read('call_opening_budget.json')
names=['N006 · learned half correction','Hybrid152k','CALL4 · 512 updates']
scores=[[next(r['defender_win_percent'] for r in item['rows'] if r['defender']==s and r['attacker_decisions']==s+1) for s in (0,1)] for item in (n,hybrid)]
scores.append([r['defender_win_percent'] for r in next(r for r in call['rows'] if r['updates']==512)['scores']])
if exists('half_opening_budget.json'):
    half=read('half_opening_budget.json')
    done=[r for r in half['rows'] if r['updates']==512]
    if done:
        names.append('HALF0 · 512 updates');scores.append([r['defender_win_percent'] for r in done[0]['scores']])
colors=['#1f6caa','#555e69','#bd6633','#20957b']
fig,ax=plt.subplots(2,2,figsize=(13.5,9.5),layout='constrained')
for seat in (0,1):
    a=ax[0,seat]
    for i,(name,value) in enumerate(zip(names,scores)):
        a.plot(value[seat],i,'o',ms=9,color=colors[i]);a.text(value[seat]+.15,i,f'{value[seat]:.3f}%',va='center',fontsize=10)
    a.set_yticks(range(len(names)),names if seat==0 else ['N006','Hybrid152k','CALL4']+(['HALF0'] if len(names)>3 else []))
    a.invert_yaxis();a.set_ylim(len(names)-.6,-.5)
    a.set(xlabel='Defender win rate (%)',xlim=(44.5,54.5),
        title=('P1: P2 chooses its first reply, then CALLs' if seat==0 else 'P2: P1 chooses its first two moves, then CALLs'))
    a.axvline(50,color='#999',ls=':',lw=1);a.xaxis.set_major_locator(MultipleLocator(2));a.xaxis.set_minor_locator(MultipleLocator(.5))
    a.grid(axis='x',alpha=.3);a.grid(axis='x',which='minor',alpha=.12)
for seat in (0,1):
    a=ax[1,seat]
    xx=[r['updates'] for r in budget['rows']]+[512]
    yy=[r['scores'][seat]['defender_win_percent'] for r in budget['rows']]+[scores[0][seat]]
    a.plot(xx,yy,'o-',color=colors[0],ms=4,label='N006: frozen network')
    a.plot([r['updates'] for r in call['rows']],[r['scores'][seat]['defender_win_percent'] for r in call['rows']],
           's-',color=colors[2],ms=4,label='CALL4: no learned leaves')
    if exists('half_opening_budget.json') and len(names)>3:
        a.plot([r['updates'] for r in half['rows']],[r['scores'][seat]['defender_win_percent'] for r in half['rows']],
               '^-',color=colors[3],ms=5,label='HALF0: no learned correction')
    a.axhline(scores[1][seat],color=colors[1],lw=1,ls=':',label='Hybrid152k')
    a.set_xscale('log',base=2);a.set_xticks([128,256,512,1024,2048,4096]);a.xaxis.set_major_formatter(ScalarFormatter())
    a.set(title=f'P{seat+1}: opening CFR convergence',xlabel='Opening CFR+ updates (log scale)',ylabel='Defender win rate (%)')
    a.yaxis.set_minor_locator(AutoMinorLocator());a.grid(alpha=.3);a.grid(which='minor',alpha=.12);a.legend(fontsize=8)
fig.suptitle('Cheap, exact restricted-opening attacks\nAll hands and hidden opening iterates integrated · not full D1 or exact game exploitability',fontsize=15)
fig.text(.5,-.014,'Each seat has a different restricted attacker. Combined scores give only a lower bound on the full exploitability gap.',ha='center',fontsize=10)
path=Path('docs/figures/pbs_exact_opening_attack_20261117.png');fig.savefig(path,dpi=170,bbox_inches='tight');print(path)
