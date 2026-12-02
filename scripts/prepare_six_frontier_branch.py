"""Freeze the source solver implementation, adding only isolated study helpers."""
import hashlib,json,shutil
from pathlib import Path
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    original=ROOT/'artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_online_average_20261130_v2'
    destination=OUT/'runtime';helpers=['pbs_six_frontier_study.py','branch_six_frontier.py',
        'export_six_frontier_policy.py','check_six_frontier_branch.py','check_six_frontier_export.py']
    if not destination.exists():
        shutil.copytree(original,destination,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
    for name in helpers:shutil.copy2(ROOT/'scripts'/name,destination/'scripts'/name)
    if not (destination/'scripts/pbs_resource_guard.py').exists():
        shutil.copy2(ROOT/'scripts/pbs_resource_guard.py',destination/'scripts/pbs_resource_guard.py')
    checks=[]
    for p in (original/'scripts').glob('*.py'):
        if p.name in helpers:continue
        assert sha(p)==sha(destination/'scripts'/p.name),p
        checks.append(p.name)
    atomic(OUT/'branch_runtime.json',dict(source=str(original),runtime=str(destination),
        unchanged_source_modules=len(checks),study_helpers=helpers))
    print((OUT/'branch_runtime.json').read_text())

if __name__=='__main__':main()
