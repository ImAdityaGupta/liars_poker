"""Replace only the obsolete read-only dashboard; leave GPU workers alone."""
import os,signal,subprocess,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pbs_call_teacher_research import append_report

out=Path('artifacts/pbs_call_teacher_20261115');out.mkdir(exist_ok=True)
for p in Path('/proc').glob('[0-9]*/cmdline'):
    try:cmd=p.read_bytes().replace(b'\0',b' ').decode()
    except (OSError,UnicodeError):continue
    if 'monitor_pbs_call_teacher.py' in cmd:print(json.dumps(dict(already_running=int(p.parent.name))));raise SystemExit
    if 'monitor_pbs_baseline_learning.py' in cmd:os.kill(int(p.parent.name),signal.SIGTERM)
time.sleep(1)
with (out/'dashboard.log').open('a') as f:
    child=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_call_teacher.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
append_report('GPU B was verified idle before launch (68 GiB free). The action diagnosis is running; the explicit half-game check and protected-teacher fits are queued serially. Four local tests pass, including direct versus explicit half-game value equality in both seats.\n\n'
              'Plan refinement: the half mixture itself describes an explicitly solvable restricted game. Comparing its exact restricted best-response gaps with the leaf implementation separates solver error from a poor continuation assumption.\n\n'
              'The proposed learner uses only independently recomputed deeper CALL labels. Ordinary bootstrap values are saved for inspection but excluded from fitting. Start with 1,024 collection trajectories/round: opening-frontier captures are taken within the shared solve, so collecting more gameplay trajectories is not required to expose more opening queries. Three learning rounds are planned after the diagnostic and fitting gates, with controlled policy evaluations after rounds 1 and 3.\n\n'
              'Dashboard updated at <http://localhost:18810>; it distinguishes diagnostics, preparation and learning. No previous learner was resumed.')
print(json.dumps(dict(pid=child.pid,port=18810)))
