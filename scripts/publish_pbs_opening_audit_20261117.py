"""Publish small summaries and append a link to the live research review."""
import hashlib
import json
import time
from pathlib import Path

root=Path('artifacts/pbs_opening_audit_20261117')
results={p.name:json.loads(p.read_text()) for p in sorted(root.glob('*.json'))}
out=Path('docs/data/pbs_exact_opening_audit_20261117.json')
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),results=results),indent=2))
report=Path('docs/experiments/showdown_rank6/2026-11-17_18-10-00_n006_d1_precision_and_research_direction.md')
marker='### Exact restricted-opening study, 17 November'
text='''

### Exact restricted-opening study, 17 November

The follow-up is in [Exact opening attacks and bounded research diagnostics](2026-11-17_21-40-00_exact_opening_attack_diagnostic.md), with a figure and reproducible small JSON bundle.

The new restricted attacker integrates every compatible hand and hidden opening
iterate exactly, then commits to CALL. Once the opening is saved it scores in
seconds on CPU. At the same 512 opening updates, HALF0 -> N006 changes P1 wins
from **51.4146% to 52.1745%**, but P2 from **48.2365% to 46.6983%**. Hybrid152k
scores **49.5013% / 48.9889%** on those respective tests. These are restricted
full-game attacks, not full D1 or exact exploitability. A game-specific extension
proves a full-game gap floor of **1.6171% for N006**, not a gap estimate.

Additional studies measure opening convergence, prefix concentration, modest
GPU batching gains, pilot-only variance reductions and a structural consistency
failure in some neural value-head pairs. A simple consistency repair worsened
target RMSE; no production change was applied. Eleven independent enumeration
tests pass. The larger D1 precision campaign continues unchanged and is still
needed to measure later-play weaknesses; all bounded GPU probes resumed it.
'''
if marker not in report.read_text(encoding='utf8'):
    with report.open('a',encoding='utf8') as f:f.write(text)
print(json.dumps(dict(bundle=str(out),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=list(results)),indent=2))
