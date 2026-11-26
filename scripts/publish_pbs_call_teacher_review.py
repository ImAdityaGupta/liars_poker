"""Readable current summary above the preserved chronological research log."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pbs_call_teacher_research import REPORT


def main():
    root=Path('artifacts/pbs_call_teacher_20261115')
    def read(name):
        p=root/name
        return json.loads(p.read_text()) if p.exists() else {}
    audit=read('oracle_modes/results.json');prep=read('preparation/results.json');ev=read('half_exact_eval/results.json')
    lines=['<!-- CURRENT RESEARCH SUMMARY -->','## Current findings','',
        '**The most useful discovery is a solver problem with belief-dependent half-mixture leaves.** The leaf formula agrees with the explicit restricted game. However, our linear-weighted modified CFR-AVG shortcut can move away from equilibrium as we add updates. Exact reweighting of the same continuation decisions performs far better.',
        '', 'The distinction is concrete: choose a continuation action using the average opponent range, then score that action using the current range. The shortcut instead extrapolates changes in the two hand-value vectors. When a best continuation action switches, the other player\'s individual hand values can jump; extrapolating those changes is unreliable. This is an explanation supported by the oracle comparison, not a proof covering every previous neural run.']
    rr=audit.get('rows',[])
    if audit.get('complete'):
        lines+=['','### Same restricted game, different solvers','','Mean over three saved PBSs and their seat mirrors. No network or rollout noise is involved. The gap is half NashConv in percentage points for this restricted game only.',
            '', '| Solver | 128 updates | 512 updates | 2,048 updates |','|---|---:|---:|---:|']
        for mode,title in [('explicit','Explicit full restricted game'),('modified','Old modified CFR-AVG'),('modified_linear_regret','Modified + linear regret weights'),('current','Current-belief oracle'),('average_exact','Exact average-belief reweighting')]:
            means=[]
            for n in (128,512,2048):
                values=[r['gap_percent'] for r in rr if r['mode']==mode and r['updates']==n];means.append(sum(values)/len(values))
            lines.append('| '+title+' | '+' | '.join(f'{v:.4f}%' for v in means)+' |')
        lines+=['','For oracle methods, the reported profile appends a newly optimal suffix at final average beliefs. It is not the realization-weighted average of all earlier suffix policies, so its remaining gap can differ from the explicit solver\'s. We also record each seat\'s security value: the old shortcut produces poor opponent-prefix policies even independently of this suffix-averaging distinction.']
        refs={(r['last'],r['actor']):r for r in rr if r['mode']=='explicit' and r['updates']==2048}
        lines+=['','A cleaner comparison holds fixed the early policy of the player who has no extra leaf decision, and best-responds with the other player throughout the restricted game. This does not depend on which suffix policy we append. The 2,048-update explicit solve supplies lower/upper bounds on the restricted game value.',
            '', '| 512-update solver | Mean opponent-prefix security loss, bounded (pp) |','|---|---:|']
        for mode in ('modified','current','average_exact'):
            bounds=[]
            for r in rr:
                if r['mode']!=mode or r['updates']!=512:continue
                ref=refs[r['last'],r['actor']];s=r['actor'];b=r[f'br{s}']
                bounds.append((50*max(0,b-ref[f'br{s}']),50*max(0,b+ref[f'br{1-s}'])))
            lo=sum(v[0] for v in bounds)/len(bounds);hi=sum(v[1] for v in bounds)/len(bounds)
            lines.append(f'| {mode} | {lo:.4f} to {hi:.4f} |')
        lines+=['','These are deterministic reference-solve bounds, **not confidence intervals**. They concern selected conditional subgames, not full-game exploitability.']
    if prep:
        g=prep['gate'];lines+=['','### Supervision and fitting','',
            f"Generated **{g['rows']}** independently solved targets in 20 minutes, including **{g['early_nonterminal']} nonterminal ply-four positions across 49 public groups**. Twelve early positions are held out by public history. Compute and fitting weights reserve 65% for this early frontier, 25% for later nonterminal positions and 10% for terminal tails.",
            '', 'On this small held-out set, selected RMSE was 0.19875 for a CALL residual, 0.18491 for the matched half-mixture residual, and 0.19080 for the compact CALL residual. This does **not** establish that CALL is the better baseline. The half-mixture\'s poor earlier play cannot be explained solely by its fitting error.']
    lines+=['','### Decision and current work','',
        'Hold the staged three-round CALL-residual training launch. First evaluate the exact-reweighting half-mixture policy with the same horizon and 512 updates as the earlier half-mixture control. This addresses the newly discovered failure directly; another long fitting run would mix solver and learning effects.',
        '', 'Use hybrid152k only for evaluation. Public trajectories are fresh, hands are integrated exactly, and independent hybrid-rollout action controls reduce variance. Fixed coefficients are chosen in advance. These whole-game percentages are **not exploitability**.']
    if ev:
        z=ev['unit_4096'];lines+=['','| Policy | P1 wins [95% CI] | P2 wins [95% CI] |','|---|---:|---:|',
            '| Old modified half-mixture |49.050% [48.505,49.594]|39.538% [38.541,40.535]|',
            '| Exact-reweighting half-mixture |'+'|'.join(f"{z['per_seat'][s]:.3f}% [{z['seat_ci95'][s][0]:.3f},{z['seat_ci95'][s][1]:.3f}]" for s in (0,1))+'|']
        lines+=['',f"The changes are **+{z['per_seat'][0]-49.050:.2f} percentage points for P1** and **+{z['per_seat'][1]-39.538:.2f} for P2**. This removes the earlier P2 collapse without learning a correction. These are independent evaluations, not paired differences. The new test used 64 public trajectories per seat and took {ev['seconds']/60:.2f} minutes, including its shared opening solve; action controls reduced variance by about 28x/33x in the two seats.",
            '', '![Whole-game win rates and confidence intervals](../../figures/pbs_half_exact_scores_20261116.png)',
            '', '**Conclusion:** the solver update was a major cause of the poor half-mixture policy. This result does not establish low exploitability or superiority to our strongest search policies. The fixed-policy formula checks, exact restricted-game checks and whole-game match now point in the same direction.',
            '', '**Next decision:** preserve this exact baseline as a regression gate. Before restarting correction learning, select a neural update method that passes the same explicit-game test; two predicted hand-value vectors alone cannot be exactly reweighted as though they specified a continuation policy. A matched depth comparison is now meaningful with the corrected baseline. The finite study is complete; no new long learning job has been launched.']
    else:lines+=['','The matched whole-game result is pending. Dashboard: <http://localhost:18810>.']
    lines+=['','This exact reweighting is available because the baseline exposes an explicit continuation policy. An arbitrary network returning two hand-value vectors does not expose the same information; the fix is not automatically a drop-in replacement for every neural search.','<!-- END CURRENT RESEARCH SUMMARY -->','']
    explanation=['','### Why an accurate leaf function can still produce bad search','',
        'A small example illustrates the risk. Suppose the leaf player chooses between actions with payoffs `[+1,-1]` and `[-1,+1]` against two opponent hands. Moving the opponent belief from 49.9/50.1 to 50.1/49.9 switches the optimal action. The acting player\'s expected value barely changes, but the opponent\'s two conditional hand values swap signs.',
        '', 'Our modified linear-average update extrapolates `v_now + (t-1)/2 * (v_now-v_previous)`. A sign flip in an individual hand value can therefore create a large effective update even though the expected game value barely changed. The half-mixture reduces the size of the flip, but does not remove it. This is an explanatory toy, not a numerical measurement from the saved positions.',
        '', 'The exact method selects the action using average beliefs, freezes that action for the current update, and evaluates its payoff against current beliefs. It neither extrapolates the policy switch nor clips the resulting regret update.',
        '', '```mermaid','flowchart LR','  A[Average leaf beliefs] --> P[Choose continuation policy]','  P --> E[Evaluate that fixed policy]','  C[Current leaf beliefs] --> E','  E --> R[Counterfactual backups and CFR regrets]','```',
        '', 'Because the chosen baseline policy specifies a payoff for each compatible pair of hands, both value heads can be obtained by matrix contractions with the current hand factors. We batch these contractions; no Monte Carlo rollout or neural inference is needed for this baseline.',
        '', 'This diagnoses a failure mode of our modified implementation with this continuation oracle. It does not invalidate previously measured match results, or establish that every earlier neural experiment had the same problem.']
    lines[-2:-2]=explanation
    p=Path(REPORT);text=p.read_text(encoding='utf8');start='<!-- CURRENT RESEARCH SUMMARY -->';end='<!-- END CURRENT RESEARCH SUMMARY -->'
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before.rstrip()+'\n\n'+'\n'.join(lines)+after.lstrip('\n')
    else:
        title,body=text.split('\n',1);text=title+'\n\n'+'\n'.join(lines)+body.lstrip('\n')
    p.write_text(text,encoding='utf8')


if __name__=='__main__':main()
