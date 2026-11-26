"""Small live report: individual D1 scores, paired effects, saved-data audit."""
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_structure_20261123'
DOC=ROOT/'docs/experiments/showdown_rank6/2026-11-23_17-23-00_matrix_call_hypotheses.md'
NAMES=dict(explicit='Learned M + explicit CALL/M CFR',mandatory='Same M, mandatory continuation',
    greedy_average='Same M, greedy with retained average',greedy_requery='Same M, greedy requery',
    zero_explicit='Zero continuation + explicit CALL/M',mandatory_refit='M refitted for mandatory continuation (4k fits)',
    mandatory_refit_long='M refitted for mandatory continuation (32k fits)',
    prior_folded='CALL/M choice frozen at chance-prior ranges',
    rank4_explicit='Rank-4 M + explicit CALL/M',rank16_explicit='Rank-16 M + explicit CALL/M')

def read(path):return json.loads(path.read_text()) if path.exists() else {}
def rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []
def stat(v):
    if not v:return None
    m=100*statistics.fmean(v)
    se=100*statistics.stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0
    return dict(n=len(v),mean=m,half=1.96*se,se=se)
def show(s):return 'Pending' if not s else f'{s["mean"]:.3f}% [{s["mean"]-s["half"]:.3f}, {s["mean"]+s["half"]:.3f}]'

def main():
    output={};text=['## Live matched results','',
        'Intervals are 95% sampling intervals. Own-D1 is approximate exploitability; lower gap is better. '+
        'All arms use 4k expansion, 4096 opening updates and 512 later updates. '+
        'The zero continuation is an intentionally artificial control, not a legal fixed-policy rollout. '+
        'Control-variate estimates and intervals can extend outside 0–100%; this does not mean a negative underlying win probability.','',
        '| Frontier rule / model | P1 trajectories | P1 win vs own D1 | P2 trajectories | P2 win vs own D1 | Gap (pp) |',
        '|---|---:|---|---:|---|---|']
    reference_rows=rows(LAB/'opening_idea_study_20261122/projected4k/matches.jsonl')
    reused_reference=bool(reference_rows)
    if not reference_rows:reference_rows=rows(OUT/'explicit/matches.jsonl')
    reference={(r['seat'],r['index']):r for r in reference_rows}
    for name,label in NAMES.items():
        rr=rows(OUT/name/'matches.jsonl')
        if name=='explicit' and reference and read(OUT/'reference_parity.json').get('opening_max_error')==0:
            rr=list(reference.values())
        if not rr:continue
        ss=[stat([r['controlled'] for r in rr if r['seat']==s]) for s in (0,1)]
        gap=half=None
        if all(ss):
            gap=100-sum(s['mean'] for s in ss);half=math.hypot(*(s['half'] for s in ss))
        text.append(f'| {label} | {ss[0]["n"] if ss[0] else 0} | {show(ss[0])} | {ss[1]["n"] if ss[1] else 0} | {show(ss[1])} | '+('Pending' if gap is None else f'{gap:.3f} [{gap-half:.3f}, {gap+half:.3f}]')+' |')
        paired=[stat([reference[r['seat'],r['index']]['controlled']-r['controlled'] for r in rr
                      if r['seat']==s and (s,r['index']) in reference]) for s in (0,1)]
        pair=None
        if all(paired):
            mean=sum(s['mean'] for s in paired);ph=math.hypot(*(s['half'] for s in paired))
            pair=dict(gap_increase_pp=mean,ci=[mean-ph,mean+ph],n=[s['n'] for s in paired])
        output[name]=dict(scores=ss,gap=gap,gap_half=half,paired=pair)
    text+=['','### Paired differences from the explicit-CFR reference','',
        'Use the same seed prefix in each seat. Positive values mean a larger (worse) gap. '+
        ('The explicit-CFR row above reuses its existing256/seat panel; its64 new duplicate checks are not counted twice. ' if reused_reference else 'This local mirror currently shows the32/seat matched control. ')+
        'Reference reuse is supported by bit-exact opening/handoff and 64-trajectory checks.','',
        '| Arm | Paired trajectories P1/P2 | Increase in gap (pp), 95% CI |','|---|---:|---|']
    for name,r in output.items():
        p=r['paired']
        if p:text.append(f'| {NAMES[name]} | {p["n"][0]}/{p["n"][1]} | {p["gap_increase_pp"]:.3f} [{p["ci"][0]:.3f}, {p["ci"][1]:.3f}] |')
    audit=read(OUT/'data_audit.json')
    if audit:
        text+=['','### Frozen-data compression and baseline screen','',
            'Same cycle21 PBS/target records. These are prediction errors, not policy scores. '+
            'Rank reductions approximate the learned payoff matrices; they are not independently trained models.','',
            '| Model | Training posterior RMSE | Held-out posterior RMSE | Actor chooses continuation strictly (held-out posterior mass) |',
            '|---|---:|---:|---:|']
        for name,r in audit['variants'].items():
            text.append(f'| {name} | {r["train"]["posterior_rmse"]:.5f} | {r["heldout"]["posterior_rmse"]:.5f} | {100*r["heldout"]["actor_strict_continue_fraction"]:.2f}% |')
    for filename in ('mandatory_fit.json','mandatory_refit_long_fit.json'):
        fit=read(OUT/filename)
        if not fit:continue
        text+=['','### Refit for mandatory continuation','',
            f'Start from the same projected M and fit the same 47,201 PBS records for {fit["steps"]:,} additional Adam updates. '+
            'The prediction model now has no CALL choice. This tests recovery after changing the fitting objective; '+
            'it is not a complete repeated-learning comparison.','',
            '| Fitting updates | Training RMSE | Held-out RMSE |','|---:|---:|---:|']
        for r in fit['curves']:text.append(f'| {r["step"]} | {r["train"]:.5f} | {r["heldout"]:.5f} |')
        end=fit['curves'][-1]
        if 'heldout_call_floor' in end:
            floor=end['heldout_call_floor']
            text+=['',f'At the final fit, the mandatory model predicts less than the exact legal CALL value on '+
                f'{100*floor["mass"]:.2f}% of held-out posterior actor-hand mass. '+
                f'The mean shortfall over all that mass is {floor["mean_shortfall"]:.5f} signed utility; '+
                f'the corresponding target shortfall is {floor["target_mean_shortfall"]:.5f}. '+
                'This measures a legal-action inconsistency, independently of the whole-game scores.']
    marker='<!-- AUTO RESULTS -->'
    base=DOC.read_text(encoding='utf-8').split(marker)[0].rstrip()
    DOC.write_text(base+'\n\n'+marker+'\n\n'+'\n'.join(text)+'\n',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    valid=[(k,v) for k,v in output.items() if v['gap'] is not None]
    fig,axs=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw={'width_ratios':[1.35,1]})
    short=dict(explicit='Learned M + explicit CFR',mandatory='Same M; CALL removed',
        greedy_average='Greedy; retained average',greedy_requery='Greedy requery',
        zero_explicit='Zero M + explicit CFR',mandatory_refit='Mandatory M; refit4k',
        mandatory_refit_long='Mandatory M; refit32k',prior_folded='Choice frozen at prior')
    for i,(k,v) in enumerate(valid):
        axs[0].errorbar(v['gap'],i,xerr=v['gap_half'],fmt='o',capsize=4,
                       color='#0b8b81' if k=='explicit' else '#465f90')
    axs[0].set_yticks(range(len(valid)),[short.get(k,k) for k,v in valid]);axs[0].invert_yaxis()
    axs[0].set_xscale('symlog',linthresh=1)
    axs[0].set_xticks([0,1,2,5,10,20,50,100]);axs[0].xaxis.set_major_formatter(ScalarFormatter())
    lows=[v['gap']-v['gap_half'] for k,v in valid]
    highs=[v['gap']+v['gap_half'] for k,v in valid]
    axs[0].set_xlim(min([0.]+lows),max([100.]+highs)*1.05)
    axs[0].set_xlabel('Own-D1 gap (percentage points; lower is better)\nSymmetric-log scale; linear between −1 and +1')
    axs[0].set_title('Whole-game results · 95% sampling intervals')
    axs[0].grid(axis='x',which='both',alpha=.22)
    if audit:
        variants=audit['variants'];names=list(variants)
        axs[1].plot(range(len(names)),[variants[k]['train']['posterior_rmse'] for k in names],'o-',label='Training')
        axs[1].plot(range(len(names)),[variants[k]['heldout']['posterior_rmse'] for k in names],'s-',label='Held-out histories')
        axs[1].set_xticks(range(len(names)),names,rotation=35,ha='right')
        axs[1].set_ylabel('Posterior-weighted RMSE (signed utility)')
        axs[1].set_title('Fixed data · CALL/M prediction model')
        axs[1].legend(frameon=False);axs[1].grid(alpha=.22)
    fig.suptitle('What does the explicit CALL/M continuation game contribute?',fontsize=14)
    fig.tight_layout()
    figure=ROOT/'docs/figures/pbs_matrix_structure_20261123.png'
    fig.savefig(figure,dpi=160);plt.close(fig)

if __name__=='__main__':main()
