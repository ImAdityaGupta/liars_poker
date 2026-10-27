"""User-authorized pause of rho's resumable column stage, without stopping VM."""
import json,os,signal,time
from pathlib import Path
root=Path('artifacts/cfr69_rho_meta_20261026')
state=json.loads((root/'status.json').read_text());pid=int(state['pid'])
if state.get('status')=='paused':print('Already paused');raise SystemExit(0)
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ')
assert b'run_cfr69_rho_meta.py' in cmd and state['stage'].startswith('column_')
os.kill(pid,signal.SIGSTOP)
def children(parent):
    found=[]
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            lines=p.read_text().splitlines();ppid=int(next(x.split()[1] for x in lines if x.startswith('PPid:')))
            if ppid==parent:found.append(int(p.parent.name))
        except (OSError,StopIteration):pass
    return found
pending=children(pid);desc=[]
while pending:
    p=pending.pop();desc.append(p);pending.extend(children(p))
(root/'attack_pause.json').write_text(json.dumps(dict(prior=state,pid=pid,descendants=desc,paused=time.time()),indent=2))
for p in reversed(desc):
    try:os.kill(p,signal.SIGTERM)
    except ProcessLookupError:pass
os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
time.sleep(2)
state.update(status='paused',updated=time.time(),error='Paused by user for two-decision P2 attacker evaluation; completed column blocks preserved.')
tmp=root/'status.pause.tmp';tmp.write_text(json.dumps(state,indent=2));os.replace(tmp,root/'status.json')
print(json.dumps(dict(paused_pid=pid,child_processes=len(desc),progress=json.loads(Path(state['progress']).read_text()))))
