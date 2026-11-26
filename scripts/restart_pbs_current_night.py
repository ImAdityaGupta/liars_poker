"""Repair notes and restart the finite scorer before the verified learner queue."""
import os,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
note='''
### 16 November 05:10 UTC: scorer boundary fix and smoke

The first D1 pilot built its shared opening in 12.68 minutes, but stopped at
the first four-ply handoff: the new scorer checked negative child indices,
whereas a depth frontier is a real node with zero outgoing edges. Corrected
the frontier check and added a forced-four-raise regression test (10 response
tests now pass). No score was produced by that failed attempt. Cached attacker
queries remain valid; only the scorer changed. The bounded pilot is restarted.

The neural GPU smoke completed collection, protected labels, fitting and play.
Its tiny held-out sample preferred the initial model, legitimately retaining
empty Adam state. Resume validation now accepts this legitimate state instead
of requiring an accepted fit. Numerical gates explicitly use a nonzero neural
residual even if the smoke rejected its fit. The full learner is still gated.
'''
for name in ('2026-11-16_04-08-00_5v5_block_aware_d1.md','2026-11-16_04-50-00_5v5_current_half_correction_overnight.md'):
    with (Path('docs/experiments/showdown_rank6')/name).open('a') as f:f.write(note)
subprocess.run([sys.executable,'scripts/launch_pbs_d1_pilot.py'],check=True)
subprocess.run([sys.executable,'scripts/launch_pbs_current_half_night.py'],check=True)
