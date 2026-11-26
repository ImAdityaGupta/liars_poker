"""Queue a checkpoint callback at a Python boundary; retain the old process."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

root=Path('artifacts/pbs_own_d1_20261119')
pid=json.loads((root/'worker_pid.json').read_text())['pid']
assert b'run_pbs_general_d1.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
out=root/'preserved_openings';out.mkdir(exist_ok=True)
assert not (out/'live_addresses.json').exists(), 'Already captured; do not inject twice'
code="exec(compile(open('scripts/pbs_capture_live_openings.py','rb').read(),'scripts/pbs_capture_live_openings.py','exec'),{})"
# The callback is queued with the thread-safe CPython API, not executed inside
# an arbitrarily interrupted CUDA/Python frame. strdup keeps its argument alive
# after debugger detachment (a negligible one-shot allocation).
commands=['set pagination off',f'attach {pid}',
          'set $pbs_code = (char*)strdup('+json.dumps(code)+')',
          'set $pbs_rc = (int)Py_AddPendingCall((int (*)(void *))PyRun_SimpleString, (void*)$pbs_code)',
          'print $pbs_rc','detach','quit']
script=out/'capture.gdb';script.write_text('\n'.join(commands)+'\n')
with (out/'capture_gdb.log').open('w') as log:
    result=subprocess.run(['gdb','-q','-batch','-x',str(script)],stdout=log,stderr=subprocess.STDOUT,timeout=30)
if result.returncode:
    os.kill(pid,signal.SIGSTOP)
    raise RuntimeError((out/'capture_gdb.log').read_text()[-4000:])
os.kill(pid,signal.SIGCONT)
for _ in range(120):
    if (out/'live_addresses.json').exists():
        record=json.loads((out/'live_addresses.json').read_text())
        assert 'error' not in record, record
        print(json.dumps(dict(pid=pid,banks=list(record['banks']),bytes=sum(a['bytes'] for b in record['banks'].values() for a in b.values()))))
        break
    time.sleep(.5)
else:
    os.kill(pid,signal.SIGSTOP)
    raise RuntimeError('Callback did not complete; old worker retained and stopped')
