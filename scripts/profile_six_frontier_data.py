"""Read-only coverage and work estimate from saved study inputs and timings."""
from collections import Counter
import json
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.label_six_frontier import inputs

def main():
    rows=inputs(OUT/'inputs_expanded.pt');visits=torch.load(OUT/'expanded/frontiers.pt',weights_only=False)
    frequency=Counter(r['last'] for r in visits);done={p.stem for p in (OUT/'labels/e65536_u512/rows').glob('*.pt')}
    report=[]
    for last in sorted({r['last'] for r in rows}):
        group=[r for r in rows if r['last']==last];pending=sum(r['key'] not in done for r in group)
        spec=OUT/f'teachers/e65536/tree_{last:02d}.json'
        edges=json.loads(spec.read_text())['edges'] if spec.exists() else min(68000,2**(69-last)-2)
        seconds=max(.01,(3.8-.038*last)*edges/65536)*pending
        report.append(dict(last=last,total=len(group),pending=pending,original_train=sum(r['kind']=='original' and r['family']=='train' for r in group),
            original_valid=sum(r['family']=='valid' for r in group),augmented=sum(r['kind']!='original' for r in group),
            frontier_visits=frequency[last],estimated_remaining_seconds=seconds))
    result=dict(total=len(rows),completed=len(done),pending=sum(r['pending'] for r in report),
        frontier_plies=dict(Counter(r['history'].bit_count() for r in visits)),source_claim_visits=dict(frequency),
        estimated_remaining_hours=sum(r['estimated_remaining_seconds'] for r in report)/3600,
        estimate_note='Approximate interpolation of measured batch16 runtime, including cheap terminal trees; excludes future fits/evals.',
        claims=report)
    atomic(OUT/'data_profile.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='claims'},indent=2))

if __name__=='__main__':main()
