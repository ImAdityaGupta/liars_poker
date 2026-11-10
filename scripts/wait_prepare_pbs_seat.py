"""Finish the authorized round28 check before migrating the common model."""
import json,subprocess,sys,time
from pathlib import Path
root=Path('/root/liars_poker');old=root/'artifacts/pbs55_cold_features_20261109'
while True:
    try:
        s=json.loads((old/'summary.json').read_text())
        status=json.loads((old/'status.json').read_text())
        ready=s['active']['round']==28 and s['active'].get('completed') and status['kind']=='completed'
    except (OSError,ValueError,KeyError):ready=False
    if ready:break
    time.sleep(10)
subprocess.run([sys.executable,'scripts/prepare_pbs_seat_initial.py'],cwd=root,check=True)
