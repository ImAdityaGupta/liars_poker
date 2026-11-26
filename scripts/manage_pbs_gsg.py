"""Terminate explicitly superseded paused workers, preserving disk artifacts."""
import json,os,signal,time
from pathlib import Path

if __name__=='__main__':
    out=Path('artifacts/pbs_gsg_20261118');out.mkdir(parents=True,exist_ok=True)
    expected={11478:'run_pbs_d1_precision.py',11611:'run_pbs_d1_precision.py',
              30932:'queue_pbs_handoff_confirmation.py',31200:'run_pbs_handoff_study.py'}
    rows=[]
    for pid,script in expected.items():
        proc=Path(f'/proc/{pid}')
        if not proc.exists():continue
        cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        assert script in cmd,(pid,cmd)
        assert 'T (stopped)' in (proc/'status').read_text(),(pid,'not suspended')
        os.kill(pid,signal.SIGKILL)
        rows.append(dict(pid=pid,command=cmd,action='terminated_suspended_worker'))
    record=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),workers=rows,
                artifacts='All completed on-disk artifacts retained; no automatic resume.')
    (out/'pause_receipt.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
