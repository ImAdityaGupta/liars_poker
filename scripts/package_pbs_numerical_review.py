"""Small explicit source bundle for the paused GPU B diagnostic."""
import hashlib,json,tarfile
from pathlib import Path
files=['scripts/pbs_cfr_avg_numerics.py','scripts/pbs_broad_avg.py','scripts/pbs_seat_search.py',
    'scripts/pbs_representation_runtime.py','scripts/pbs18_core.py','scripts/pbs_selective_search.py',
    'scripts/pbs_terminal_solver.py','scripts/benchmark_pbs_terminal.py','scripts/run_pbs_numerical_review.py',
    'tests/test_pbs_cfr_avg_numerics.py','tests/test_pbs_terminal_solver.py','tests/test_pbs_broad_avg.py']
files += [p for p in ['scripts/probe_pbs_numerical_review.py','scripts/pbs_call_split_diagnostic.py',
    'scripts/probe_pbs_call_split.py','scripts/trace_pbs_numerical_divergence.py',
    'scripts/audit_pbs_ply_coverage.py','scripts/summarize_pbs_numerical_review.py',
    'tests/test_pbs_call_split.py','scripts/benchmark_pbs_terminal_vs_neural.py',
    'scripts/run_pbs_review_followup.py'] if Path(p).exists()]
out=Path('artifacts/pbs_numerical_review_20261114');out.mkdir(exist_ok=True)
target=out/'source.tar.gz'
with tarfile.open(target,'w:gz') as f:
    for name in files:f.add(name,arcname=name,recursive=False)
print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
