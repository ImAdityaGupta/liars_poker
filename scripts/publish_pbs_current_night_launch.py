"""Publish measured pilot/gate results without touching GPU computation."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scripts.run_pbs30 import atomic_json

out=Path('artifacts/pbs_current_half_20261116');pilot=Path('artifacts/pbs_block_d1_pilot_20261116')
r=json.loads((pilot/'results.json').read_text());assert r['complete'] and r['records']==16
for s in r['seats']:
    for c in s['controlled']:c['ci_method']='independent trajectories; predeclared unit coefficient (not fitted); normal approximation'
atomic_json(pilot/'results.json',r)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
rows=[]
for seat,(s,ax) in enumerate(zip(r['seats'],axes)):
    vs=[s['raw'],s['controlled'][1]]
    y=[z['win_percent'] for z in vs];ci=[z['ci95'] for z in vs]
    ax.errorbar([0,1],y,yerr=[[v-c[0] for v,c in zip(y,ci)],[c[1]-v for v,c in zip(y,ci)]],fmt='o',capsize=6,color=['#137e81','#485bb6'][seat])
    ax.set(xticks=[0,1],xticklabels=['Hand integration','+ rollout action control'],ylabel='Defender win rate (%)',title=f'P{seat+1} vs approximate block D1',ylim=(0,75))
    ax.axhline(50,ls=':',color='#888');ax.grid(axis='y',alpha=.3);ax.yaxis.set_minor_locator(AutoMinorLocator());ax.grid(which='minor',axis='y',alpha=.12)
    for i,v in enumerate(y):ax.annotate(f'{v:.2f}%',(i,v),xytext=(8,0),textcoords='offset points')
    rows.append(f'| P{seat+1} | {y[0]:.2f}% [{ci[0][0]:.2f}, {ci[0][1]:.2f}] | {y[1]:.2f}% [{ci[1][0]:.2f}, {ci[1][1]:.2f}] | {s["variance_reduction"][1]:.1f}x |')
fig.suptitle('Small fixed-N pilot: 8 independent trajectories per seat\nNormal 95% intervals; finite hidden-state approximation is not in the intervals',fontsize=11)
fig.savefig('docs/figures/pbs_block_d1_pilot_20261116.png',dpi=160);plt.close(fig)
b=json.loads((out/'batch_tuning.json').read_text())['chosen']
note=f'''
## Completed pilot and verified launch ({time.strftime('%H:%M UTC',time.gmtime())})

| Defender | Hand-integrated score [95% CI] | Controlled score [95% CI] | Sample variance reduction |
|---|---|---|---|
'''+ '\n'.join(rows)+f'''

Target: the earlier **average-exact half-mixture** policy, with four-ply
opening/two-ply middle, 512 updates. This is not the new learner's round-zero
policy. Attacker: exact fresh-iterate moments, four sampled past hidden states,
all legal D1 raises, no actual scoring draw or private hand supplied. Maximum
unsupported scoring mass was zero in these trajectories, which is a support
check, not an accuracy guarantee for the four-state approximation.

The successful pass took **{r['seconds']/60:.2f} minutes**, including
**{r['opening_seconds']/60:.2f} minutes** for the shared opening. It reused
valid attacker queries from the two failed scorer attempts, so this is not
a fully cold end-to-end cost. Both failed attempts and their fixes are logged
above. Controls added **{r['controls']['seconds']:.2f} seconds**. The unit
coefficient was fixed in advance, not fitted to these eight scoring outcomes.

The result is a warning about P1 vulnerability despite good fixed-hybrid
scores. Eight trajectories cannot characterize the variance gain reliably;
the intervals use a normal approximation and omit attacker approximation error.
No exploitability claim is made. Further D1 evaluation is not queued tonight.

![Controlled D1 pilot](../../figures/pbs_block_d1_pilot_20261116.png)

### Learner checks and sequence

18 local tests pass. The GPU smoke completed collection, deeper query labels,
fitting, controlled play and checkpoint reload. Direct learned backups agree
with independent tree calculations within 2.3e-7; graph/eager policies agree
exactly at the tested depths. Eighteen batch cases swept through128, choosing
`{json.dumps(b)}`. The last valid cold fit may be retained; rejected fits keep
the exact zero-correction fast path on both continuation and resume.

The production worker launched at05:47 UTC. It first measures its own
zero-correction baseline, then collects4096 episodes and deeper protected
frontier labels per round, fits with persistent Adam, and repeats indefinitely.
Periodic controlled evaluation uses hybrid152k only as a held-out opponent.
No search is restarted inside a retained block. The former modified-CFR-AVG
finite difference is not used. Logs, scores and round snapshots are automatic.
'''
for name in ('2026-11-16_04-08-00_5v5_block_aware_d1.md','2026-11-16_04-50-00_5v5_current_half_correction_overnight.md'):
    with (Path('docs/experiments/showdown_rank6')/name).open('a') as f:f.write(note)
print(json.dumps(dict(pilot_minutes=r['seconds']/60,chosen=b)))
