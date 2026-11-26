"""Export only compact numeric evidence from the finite learning studies."""
import json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121'

def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []

result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'evaluations':{},'studies':{}}
result['trajectories']={}
result['openings']={}
for path in sorted((OUT/'evaluations').glob('*/evaluations.jsonl')):
    result['evaluations'][path.parent.name]=rows(path)
    result['trajectories'][path.parent.name]=[{k:r[k] for k in ('seat','index','controlled','score','plies')} for r in rows(path.parent/'matches.jsonl') if r['opponent']=='D1' and r['round']==-1]
    if (path.parent/'opening_summary.json').exists():result['openings'][path.parent.name]=json.loads((path.parent/'opening_summary.json').read_text())
reference=ROOT/'artifacts/pbs_sog_cold_20261121/evaluations.jsonl'
result['reference_evaluations']=rows(reference)
for name in ('expanded','output_screen','neural_teacher','coverage','simultaneous','augmentation',
             'query_coverage_fit','raw_loss','avg_teacher','value_consistency','envelope_fit','floor_fit','matrix_fit','matrix_choice_fit',
             'choice_oracle','compact_matrix','hand_messages','closed_tails','interior_target',
             'matrix_budget','fast_choice','bayesian_matrix','d1_numerical','mixed_roots','shared_payoff'):
    result['studies'][name]=rows(OUT/(name+'_events.jsonl'))
for name in ('last_claim','last_claim_v2','last_2_claims'):
    result['studies'][name]=rows(OUT/name/'events.jsonl')
for name in ('zero_range_target_audit','inference_parity_diagnosis'):
    path=OUT/(name+'.json')
    if path.exists():result['studies'][name]=json.loads(path.read_text())
for path in sorted(set(OUT.glob('cycles_*/evaluations.jsonl'))|set(OUT.glob('matrix_cycles*/evaluations.jsonl'))):
    result['evaluations'][path.parent.name]=rows(path)
    result['studies'][path.parent.name]=rows(path.parent/'events.jsonl')
    result['trajectories'][path.parent.name]=[{k:r[k] for k in ('round','seat','index','controlled','score','plies')} for r in rows(path.parent/'matches.jsonl') if r['opponent']=='D1']
(OUT/'summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'file':str(OUT/'summary.json'),'bytes':(OUT/'summary.json').stat().st_size,
                  'panels':len(result['evaluations']),'utc':result['utc']}))
