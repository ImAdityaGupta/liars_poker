"""Explicit small source bundle; never packages experiments or credentials."""
from pathlib import Path
import hashlib,json,tarfile
files=['scripts/pbs_broad_avg.py','scripts/pbs_broad_collection.py','scripts/pbs_protected_supervision.py',
       'scripts/probe_pbs_protected_supervision.py','scripts/run_pbs_supervision_pilot.py',
       'scripts/pbs_terminal_solver.py','scripts/audit_pbs_supervision_pilot.py',
       'scripts/refine_pbs_supervision_pilot.py','scripts/check_pbs_query_teacher_paths.py',
       'scripts/plot_pbs_protected_supervision.py','tests/test_pbs_terminal_solver.py',
       'tests/test_pbs_protected_supervision.py']
out=Path('artifacts/pbs_query_revamp_20261114');out.mkdir(exist_ok=True)
target=out/'source.tar.gz'
with tarfile.open(target,'w:gz') as f:
    for name in files:f.add(name,arcname=name,recursive=False)
print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest())))
