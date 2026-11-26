"""Switch this finite evaluation at a saved cohort, preserving completed scores."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path('artifacts/pbs_call_depth_eval_20261115')
launch=json.loads((root/'launch.json').read_text());pid=launch['pid']
while True:
    if (root/'games_depth4.json').exists():
        print('Evaluation already complete; no restart needed.',flush=True);raise SystemExit
    if (root/'failed.json').exists():raise RuntimeError('Evaluation failed before handoff')
    path=root/'partial_depth4.json'
    partial=json.loads(path.read_text()) if path.exists() else {}
    if partial.get('completed_per_seat',0)>=128:break
    if not Path(f'/proc/{pid}').exists():raise RuntimeError('Evaluator exited before handoff')
    time.sleep(2)
command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert 'run_pbs_call_depth_eval.py' in command and str(root) in command
(root/'partial_before_fast.json').write_text(json.dumps(partial))
os.kill(pid,signal.SIGTERM)
for _ in range(60):
    if not Path(f'/proc/{pid}').exists():break
    time.sleep(1)
else:raise RuntimeError('Old evaluator did not exit; refusing duplicate launch')
args=launch['args'];cmd=[sys.executable,'-u','scripts/run_pbs_call_depth_eval.py','--resume-partial','--detach']
for key in ('out','games','updates','cohort','seed','opponent','baseline'):cmd.extend(['--'+key,str(args[key])])
print(subprocess.check_output(cmd,text=True),flush=True)
