"""Status/pause/resume a launched six-ply run using its frozen recipe and code."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from scripts.pbs_six_common import OUT,atomic,sha


def main(a):
    folder=(OUT/a.tag).resolve()
    if folder.parent!=OUT.resolve():raise ValueError('Run must be directly within the six-ply study')
    receipt=json.loads((folder/'launch.json').read_text())
    status=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
    pid=receipt['pid'];proc=Path(f'/proc/{pid}/cmdline')
    alive=proc.exists() and b'scripts.run_pbs_uniform_six' in proc.read_bytes() and a.tag.encode() in proc.read_bytes()
    if a.command=='status':print(json.dumps(dict(pid=pid,running=alive,status=status)));return
    if a.command=='pause':
        (folder/'STOP').write_text('Pause requested at next committed update\n')
        if a.interrupt_selection and alive:
            # Selection is read-only and can take minutes. Interrupt only a
            # confirmed selection pass, after checking the committed trace.
            import os, signal
            from collections import deque
            with Path(receipt['log']).open() as log:
                tail=deque(log,maxlen=20)
            events=[]
            for line in tail:
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
            latest=events[-1] if events else {}
            trace=json.loads((folder/'trace.json').read_text())
            count=len(trace['records'])
            if latest.get('stage') not in ('current_selection_values','current_selection_scores'):
                raise RuntimeError('Refusing interruption outside a read-only selection pass; normal pause remains requested')
            if status.get('stage')!='growing' or count!=status['update']:
                raise RuntimeError('Selection boundary does not match committed progress')
            atomic(folder/'interrupted_selection.json',dict(update=count,event=latest,utc=time.time()))
            os.kill(pid,signal.SIGKILL)
            atomic(folder/'status.json',dict(stage='paused_at_committed_update',update=count,
                note='Read-only growth selection interrupted for performance diagnostics; all committed updates retained'))
            print('Read-only selection interrupted; committed updates retained.');return
        print('Pause requested; completed progress is retained.');return
    if alive:raise RuntimeError(f'Training already runs as PID {pid}')
    frozen=Path(receipt['cwd']);manifest=json.loads((frozen/'source_manifest.json').read_text())
    if manifest['source_sha256']!=receipt['source_sha256']:raise ValueError('Runtime identity changed')
    for name,digest in manifest['files'].items():
        if sha(frozen/name)!=digest:raise ValueError(f'Frozen source changed: {name}')
    if status.get('stage')=='training_complete_trace_saved' and a.target_final_updates is None:
        raise ValueError('Run is complete; explicitly provide a larger --target-final-updates to extend it')
    args=list(receipt['command'])
    if '--resume' not in args:args.append('--resume')
    if '--target-final-updates' in args:
        i=args.index('--target-final-updates');del args[i:i+2]
    if a.target_final_updates is not None:args+=['--target-final-updates',str(a.target_final_updates)]
    # This is a control marker, never experiment data.
    (folder/'STOP').unlink(missing_ok=True)
    with Path(receipt['log']).open('ab',buffering=0) as output:
        child=subprocess.Popen(args,cwd=frozen,stdin=subprocess.DEVNULL,stdout=output,
            stderr=subprocess.STDOUT,start_new_session=True)
    receipt.update(pid=child.pid,command=args,resumed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(folder/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['status','pause','resume'])
    p.add_argument('--tag',default='production_uniform6_10m_v1')
    p.add_argument('--target-final-updates',type=int)
    p.add_argument('--interrupt-selection',action='store_true',help='Pause a confirmed read-only growth pass without waiting for it to finish')
    main(p.parse_args())
