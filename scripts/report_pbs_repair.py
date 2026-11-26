"""Publish the bounded matched-root evidence; no GPU work or policy changes."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('artifacts/pbs_repair_20261120')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')


def main(a):
    data=json.loads((OUT/'diagnostic_results.json').read_text())['rows']
    rows={(r['index'],r['arm']):r for r in data};ids=sorted(i for i,arm in rows if arm=='half512')
    assert len(ids)==6,'Wait for the predeclared pilot to finish'
    fig,axes=plt.subplots(2,1,figsize=(11.5,8),layout='constrained')
    xx=np.arange(len(ids));w=.26
    for dx,key,label,color in [(-w,'call_assumed','CALL value under carried beliefs','#627d98'),
                               (0,'call_actual','CALL value against actual attacker range','#26a6a1'),
                               (w,'call_probability','Original local solver: probability of CALL','#d77743')]:
        bars=axes[0].bar(xx+dx,[100*rows[i,'half512'][key] for i in ids],width=w,label=label,color=color)
        axes[0].bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
    axes[0].set(ylabel='Percent',ylim=(0,108),xticks=xx,xticklabels=[f'{i}\nclaim {rows[i,"half512"]["last"]+1}' for i in ids],
                title='Saved attacked handoffs: beliefs can make a winning CALL look unattractive')
    axes[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=8)
    axes[0].set_title('Saved attacked handoffs: beliefs can make a winning CALL look unattractive',pad=43)
    labels={'half2048':'More updates (2,048)','neural_avg2048':'A011 leaves + CFR-AVG (2,048)',
            'full512':'All hands retained (512)','half_floor10':'10% opponent-belief mixture',
            'half_floor50':'50% opponent-belief mixture'}
    for arm,label in labels.items():
        if not all((i,arm) in rows for i in ids):continue
        axes[1].plot(xx,[100*(rows[i,arm]['call_probability']-rows[i,'half512']['call_probability']) for i in ids],
                     marker='o',label=label,linewidth=1.8)
    axes[1].axhline(0,color='#66717b',linewidth=.8)
    axes[1].set(xlabel='Saved trajectory ID (predeclared diagnostic subset)',ylabel='Change in CALL probability (pp)',xticks=xx,xticklabels=ids,
                title='Sensitivity of the same handoff decision; these are not whole-game gains')
    axes[1].legend(fontsize=8,loc='best')
    for ax in axes:
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.25);ax.minorticks_on();ax.grid(axis='y',which='minor',alpha=.1)
        ax.spines[['top','right']].set_visible(False)
    figure=Path('docs/figures/pbs_repair_20261120.png');figure.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(figure,dpi=160);plt.close(fig)
    base=[rows[i,'half512'] for i in ids]
    avg=lambda key:100*np.mean([r[key] for r in base])
    lines=['## Matched-root findings','',
        'Six predeclared attacked handoffs: two compression stress cases plus four randomly selected other handoffs. '
        'This is a diagnostic set, not an estimate of ordinary game frequency. The opening, public histories and carried beliefs are fixed.',
        '',f"Across this set, actual CALL value is **{avg('call_actual'):.2f}%**, the carried-belief estimate is **{avg('call_assumed'):.2f}%**, "
        f"and the original local solve calls **{avg('call_probability'):.2f}%** of the time. These are different quantities.",'',
        '![Handoff beliefs and matched local action changes](../../figures/pbs_repair_20261120.png)','',
        '| Change from the original local solve | Largest absolute CALL-probability change across six roots |',
        '|---|---:|']
    for arm,label in labels.items():
        if all((i,arm) in rows for i in ids):
            delta=max(abs(rows[i,arm]['call_probability']-rows[i,'half512']['call_probability']) for i in ids)
            lines.append(f'| {label} | {100*delta:.3f} pp |')
    lines.extend(['','### Interpretation and next test','',
        '- More local iterations, replacing leaf values and retaining opponent hands do not by themselves repair the tested inherited decisions. Keeping a hand represented is different from assigning it meaningful belief weight.',
        '- The belief-mixture sensitivity uses only the carried opponent factor and a uniform factor. It never sees the scoring posterior. It is an exploratory model perturbation, not a safety guarantee or an adopted production policy.',
        '- This does not establish that leaf learning or compression never matters. The fixed-handoff comparison cannot test how a different opening changes the beliefs that arrive there.',
        '- Test one complete rebuilt policy: frozen A011 learned values, modified CFR-AVG, full four-ply blocks with staged GSG expansion, and stronger iteration budgets. Its opening is recomputed. No target-policy exploitation training is performed.',
        '- Compare both seats against the previous cheap GSG attacker, a fresh prefix-exact/cheap-suffix attacker constructed from the new opening mean, and hybrid152k. Passing these attacks would not certify a low full-D1 gap.',
        '', '### Queue and reproducibility','',
        f"Candidate: `{a.name}`; {a.opening_updates:,} opening updates, 2,048 middle updates, 512 from latest-claim index48; refresh4, inference chunk{a.chunk:,}, original10^-4 compression, terminal solves with at most12 remaining claims. Growth uses three32-update selection passes and up to one additional base-tree edge budget.",
        '',
        'Generate64 independent prefixes per seat/opponent during the shared opening. Score16 first, then run A011 confirmation, then extend the candidate to32. A further64-score extension is queued only if neither restricted attack has a P1 upper interval below40%. This is a compute-allocation screen, not a significance test; the intervals measure sampling noise only.',
        'The opening saves a losslessly compressed rolling solver checkpoint every512 updates, including both alternating half-step averages and previous CFR-AVG values. Resumption is checked against uninterrupted solving. Neural residual caches are regenerated on the next scheduled fresh update; no approximate tensor precision is used. If scratch space cannot hold a new checkpoint safely, it retains the previous checkpoint and all completed prefixes and logs the deferral.',
        '',
        'A011 confirmation uses56 untouched scoring prefixes, indices8–63, all eight independent construction belief states and canonical search budgets in batches of8. The actual defender remains unchanged and uses its canonical deployed path. Early indices0–7 had already advanced under the old evaluator and are excluded. The previously reported32-game result used untouched prefixes and is unaffected. Opening/reply controls retain fixed coefficient1.',
        '',
        'The12 initial correctness tests passed, followed by the complete six-match workflow smoke (both seats against all three opponents). Two further CPU/CUDA tests verify that memory-bounded branch selection produces identical scores and restores solver state exactly. The new adapter is checked against the original HALF0 solver and the independent CFR-AVG engine, with zero-prior hand support, lossless cached residuals and compressed-prefix/RNG checks. Shared-opening routing arrays are reused; leaf rows are grouped by claim to reduce small GPU operations. Published frozen agents are unchanged.',
        '',
        'The full-size opening initially exceeded available GPU memory while the preserved paused evaluator retained6.12GiB. The fix releases temporary averaged policies before inference, chunks the CFR-AVG correction, and keeps exact learned residual caches in pinned CPU memory for the shared opening. The16,384-row inference batch was selected for memory headroom:32,768 was slightly faster but used more memory;65,536 failed the memory gate. These changes preserve tensor precision and solver arithmetic.',
        '',
        'The first production launch subsequently hit a separate memory peak during deviation-based branch selection, before the final opening solve or any scoring. The correction releases unused backup tensors and temporarily moves the unused second-half average/previous-value arrays to CPU during shared-opening branch selection, restoring them bit for bit afterward. The full-size gate was extended to include this operation. The failed launch receipt is retained separately; the replacement candidate has a new source receipt.',
        '',
        'Original own-D1 process82989 remains SIGSTOP with its live state retained. No artifact deletion, instance shutdown or learning restart is part of this queue. Artifacts: `artifacts/pbs_repair_20261120`. Dashboard: `http://localhost:18810`.',
        ''])
    for p in sorted(OUT.glob('opening_probe_*.json')):
        r=json.loads(p.read_text())
        if r.get('base_only'):continue
        lines.extend([f"Opening timing gate, chunk{r['chunk']:,}: {r['updates']} steady updates in {r['seconds']:.2f}s; peak allocated GPU memory {r['peak_gib']:.2f}GiB (this process only).",''])
        if len(r.get('measurements',[]))==2:
            old,new=r['measurements'];lines.extend([f"Claim grouping: {old['seconds']:.2f}s → {new['seconds']:.2f}s for the same {r['updates']}-update gate ({old['seconds']/new['seconds']:.2f}×). This is a short full-size timing, not an end-to-end campaign speedup.",''])
    old=REPORT.read_text(encoding='utf8');head,tail=old.split('<!-- live-repair -->',1)
    head=head.split('<!-- repair-review -->')[0]
    REPORT.write_text(head+'<!-- repair-review -->\n\n'+'\n'.join(lines)+'\n<!-- live-repair -->'+tail,encoding='utf8')
    print(json.dumps(dict(roots=ids,figure=str(figure),report=str(REPORT))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='learned_gsg2048');p.add_argument('--opening-updates',type=int,default=2048)
    p.add_argument('--chunk',type=int,default=8192);main(p.parse_args())
