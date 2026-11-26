"""Export small benchmark metadata without policy arrays/checkpoints."""
import hashlib,json
from pathlib import Path
from scripts.benchmark_pbs_large_choice import OUT
from scripts.control_pbs_leaf_study import atomic,utc

def main():
    rows=[]
    for path in sorted(OUT.glob('*.json')):
        data=json.loads(path.read_text())
        if 'seconds_per_update' in data:
            rows.append({k:v for k,v in data.items() if k!='root_policy'})
    checks={}
    for path in sorted(OUT.glob('real_hand_parity*.json')):
        data=json.loads(path.read_text())
        for row in data.get('rows',[]):row.pop('largest_policy_differences',None)
        checks[path.stem]=data
    scripts=Path(__file__).resolve().parent
    versions={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts.glob('pbs_large_*.py')}
    report=dict(utc=utc(),benchmarks=rows,checks=checks,code=versions,
                growth=json.loads((OUT/'growth_fast16/result.json').read_text()))
    atomic(OUT/'compact_metrics.json',report)
    print(json.dumps(dict(benchmarks=len(rows),bytes=(OUT/'compact_metrics.json').stat().st_size)),flush=True)

if __name__=='__main__':main()
