"""Pause the known A learner during an evaluation, preserving saved pools."""
import json, os, signal
from pathlib import Path

out=Path('/root/liars_poker/artifacts/pbs55_representation_learning_20261110')
status=json.loads((out/'status.json').read_text())
summary=json.loads((out/'summary.json').read_text())
checkpoint=out/'checkpoint.pt'
assert (out/'PAUSE').exists() and checkpoint.stat().st_size>1_000_000
assert status['kind'].startswith(('claim_order_','evaluation_'))
assert summary['active']['round']==status['round']
found=[]
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try: argv=path.read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError):continue
    if len(argv)>1 and argv[1]==b'scripts/run_pbs_representation_learning.py':found.append(int(path.parent.name))
assert len(found)==1,found
receipt=dict(saved_round=summary['active']['round'],checkpoint_bytes=checkpoint.stat().st_size,
             interrupted_status=status,completed_pools=[str(p) for p in out.glob('eval_r0021_*/pool_*.json')],pid=found[0])
Path('artifacts/pbs55_broad_validation_20261111/pause_receipt.json').write_text(json.dumps(receipt,indent=2))
os.kill(found[0],signal.SIGTERM)
print(json.dumps(receipt,indent=2))
