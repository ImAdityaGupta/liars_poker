"""Register the approved follow-up before the opening job resumes training."""
import os,json,time,signal,subprocess,shlex,sys
from pathlib import Path
root=Path('/root/liars_poker');os.chdir(root)
train=Path('artifacts/pbs_depth_A_20261111');after=Path('artifacts/pbs_opening_budget_20261111')
out=Path('artifacts/pbs_all_nodes_budget_20261111')
assert (train/'PAUSE').exists(),'Opening diagnostic must still own the training pause'
assert not (after/'resume.json').exists(),'Resume already began; do not assume this queue will be consumed'
assert not (train/'queued_all_nodes_evaluation.json').exists(),'Already queued'
out.mkdir(parents=True,exist_ok=True)
request=dict(kind='all_nodes_budget_evaluation',after=str(after),out=str(out))
(train/'queued_all_nodes_evaluation.json').write_text(json.dumps(request,indent=2))
(train/'all_nodes_diagnostic_path.txt').write_text(str(out))
(out/'status.json').write_text(json.dumps(dict(kind='queued_after_opening_comparison',
    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
(out/'queue_request.json').write_text(json.dumps(request,indent=2))
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:args=(proc/'cmdline').read_bytes().decode().split('\0')
    except (OSError,UnicodeError):continue
    if len(args)>1 and Path(args[0]).name.startswith('python') and Path(args[1]).name=='monitor_pbs_depth_learning.py' and str(train) in args:
        os.kill(int(proc.name),signal.SIGTERM)
cmd=[sys.executable,'scripts/monitor_pbs_depth_learning.py','--out',str(train),'--port','18805']
subprocess.run(['tmux','new-session','-d','-s','pbs_depth_A_all_nodes_dashboard','-c',str(root),
    shlex.join(cmd)+' >> '+shlex.quote(str(train/'dashboard.log'))+' 2>&1'],check=True)
print(json.dumps(dict(queued=request,training_resume='after both diagnostics',opening_job_untouched=True)))
