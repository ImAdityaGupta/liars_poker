"""Launch only after the complete production integration gate passed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from scripts.run_pbs_large_overnight import OUT,ROOT,recipe,read

p=argparse.ArgumentParser();p.add_argument('--old-monitor',type=int);a=p.parse_args()
gate=read(OUT/'integration_gate.json')
assert gate.get('passed') and gate['recipe']==recipe(),'Production smoke missing or code changed'
owner=read(OUT/'owner.json')
if owner:
    path=Path(f'/proc/{owner["pid"]}/cmdline')
    assert not path.exists() or b'run_pbs_large_overnight' not in path.read_bytes(),'Owner already running'
args=[sys.executable,'-m','scripts.monitor_pbs_large','--launch']
if a.old_monitor:args+=['--replace-pid',str(a.old_monitor)]
subprocess.run(args,cwd=ROOT,check=True)
subprocess.run([sys.executable,'-m','scripts.run_pbs_large_overnight','--launch'],cwd=ROOT,check=True)
