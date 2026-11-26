"""Start the finite diagnostic and refresh only GPU A's existing monitor."""
import os,signal,subprocess,sys,shlex
from pathlib import Path

root=Path('/root/liars_poker');os.chdir(root)
train=Path('artifacts/pbs_depth_A_20261111');out=Path('artifacts/pbs_opening_budget_20261111')
assert (train/'PAUSE').exists()
assert subprocess.run(['tmux','has-session','-t','pbs_opening_budget'],capture_output=True).returncode!=0
out.mkdir(exist_ok=True,parents=True)
(train/'opening_diagnostic_path.txt').write_text(str(out))
def start(name,args,log):
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(root),
        shlex.join(args)+' >> '+shlex.quote(str(log))+' 2>&1'],check=True)
start('pbs_opening_budget',[sys.executable,'-u','scripts/run_pbs_opening_budget_eval.py'],out/'run.log')
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:args=(proc/'cmdline').read_bytes().decode().split('\0')
    except (OSError,UnicodeError):continue
    if (len(args)>1 and Path(args[0]).name.startswith('python') and
        Path(args[1]).name=='monitor_pbs_depth_learning.py' and str(train) in args):
        os.kill(int(proc.name),signal.SIGTERM)
start('pbs_depth_A_diagnostic_dashboard',[sys.executable,'scripts/monitor_pbs_depth_learning.py',
    '--out',str(train),'--port','18805'],train/'dashboard.log')
print('Queued shared-opening diagnostic; GPU A dashboard refreshed; B untouched.',flush=True)
