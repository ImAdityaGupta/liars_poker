"""Update the compact whole-game evidence table from saved numeric results."""
import json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts/pbs_sog_learning_lab_20261121/summary.json'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md'
s=json.loads(DATA.read_text(encoding='utf-8'))
names={
    'small_211101':'Small network, 1,024 labels',
    'large_211101':'Large network, 1,024 labels',
    'small_expanded_211101':'Small network, 6,268 labels',
    'small_coverage_211101':'Small network, 7,292 labels + query coverage',
    'small_coverage_211101_floor':'Same coverage model + CALL floor',
    'small_floorfit_211101_floor':'Cold fit with CALL floor',
    'matrix_4000_211101':'Fixed payoff matrices',
    'matrix_choice_4000_211101':'CALL-or-matrix leaf game',
    'matrix_choice_4000_211101_explicit':'Explicit CALL-or-matrix continuation',
    'matrix_choice_4000_211101_explicit_confirm128':'Explicit continuation, 128/seat confirmation',
    'call_direct_edges16384':'CALL only, 16,384 extra growth edges',
    'call_direct':'CALL only, 128/seat comparison',
    'matrix_choice_prior_raise_explicit':'Explicit CALL or prior-best raise',
    'matrix_choice_zero_explicit':'Explicit CALL or fictitious zero payoff',
    'hybrid152_calibration':'Frozen hybrid 152k, same actual-D1 scorer',
}
rows=[('CALL-only reference',r) for r in s['reference_evaluations'] if r['opponent']=='D1' and r['round']==-1]
for tag,values in s['evaluations'].items():
    if 'smoke' in tag:continue
    for r in values:
        if r['opponent']!='D1':continue
        stable='_stableD1' in tag
        label=names.get(tag.replace('_stableD1',''),tag)
        if stable:label+=' (normalized D1)'
        if tag.startswith('cycles_'):label=f'Constrained learning cycle {r["round"]+1}'
        if tag=='matrix_cycles':label=f'Explicit continuation learning cycle {r["round"]+1}'
        if tag.startswith('matrix_cycles_'):label=f'Explicit continuation, cycle {r["round"]+1} ({tag}, normalized D1)'
        if ('_floor' in tag or tag.startswith('cycles_floor')) and 'floorNumerics2' not in tag:
            label+=' [pre-fix floor]'
        rows.append((label,r))
out=['## Whole-game evidence collected in this study','',
     'Each policy faces its **own fresh D1**. The sample count is public trajectories per seat; compatible private hands are integrated. The hybrid supplies only a scoring control. These are approximate attack gaps, not exact exploitability. Intervals are exploratory 95% normal sampling intervals; the gap interval combines independent seat variances. Evaluation times exclude the shared opening solve. The 128-trajectory confirmation includes the original 32, and its time is only the extension scoring time.','',
     'Rows marked **normalized D1** use normalized float64 defender rows and earliest-action ties within1e-12. Other rows retain the original evaluator. Different numerical conventions are not pooled; see the numerical audit below.','',
     '**Pre-fix floor** marks policies affected by the later-discovered CALL-floor numerical defect. Those rows are historical evidence, not clean architecture comparisons. The direct CALL and explicit continuation-game models do not use that adapter.','',
     '| Candidate | Trajectories P1/P2 | P1 win, 95% CI | P2 win, 95% CI | D1 gap, 95% CI (pp) | Evaluation |',
     '|---|---:|---:|---:|---:|---:|']
for name,r in rows:
    a,b=r['scores']['P1'],r['scores']['P2'];gap=100-a['win_percent']-b['win_percent']
    half=math.sqrt(sum(((z['ci95'][1]-z['ci95'][0])/2)**2 for z in (a,b)))
    def f(z):return f"{z['win_percent']:.2f}% [{z['ci95'][0]:.2f}, {z['ci95'][1]:.2f}]"
    out.append(f'| {name} | {a["n"]}/{b["n"]} | {f(a)} | {f(b)} | {gap:.2f} [{gap-half:.2f}, {gap+half:.2f}] | {r["seconds"]/60:.1f} min |')
text='\n'.join(out)+'\n'
start='<!-- LAB_SCORE_TABLE_START -->';end='<!-- LAB_SCORE_TABLE_END -->'
doc=REPORT.read_text(encoding='utf-8')
if start in doc:
    before,tail=doc.split(start,1);_,after=tail.split(end,1);doc=before+start+'\n'+text+end+after
else:doc+='\n'+start+'\n'+text+end+'\n'
REPORT.write_text(doc,encoding='utf-8');print(text)
