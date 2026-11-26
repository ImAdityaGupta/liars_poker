"""Queue one matched policy evaluation after the finite oracle audit."""
import json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
from scripts.pbs_call_teacher_research import append_report


def main():
    root=Path('artifacts/pbs_call_teacher_20261115');audit=root/'oracle_modes'
    while True:
        path=audit/'results.json';r=json.loads(path.read_text()) if path.exists() else {}
        if r.get('complete'):
            time.sleep(2)  # Let the audit finish its report and release the GPU lock.
            break
        if (audit/'failed.json').exists():return
        time.sleep(10)
    rows=r['rows'];n=512
    old=[z['gap_percent'] for z in rows if z['mode']=='modified' and z['updates']==n]
    exact=[z['gap_percent'] for z in rows if z['mode']=='average_exact' and z['updates']==n]
    assert len(old)==len(exact)==6 and sum(exact)<.5*sum(old),(old,exact)
    append_report('Decision after the oracle audit: run one matched whole-game evaluation of exact average-belief continuation reweighting,64 public trajectories/seat,512 updates. Keep the same half-mixture, legal actions, horizon and hybrid152k reference as the previous zero-correction experiment. No value network is used.\n\n'
        'Why this comes before further learning: the half offset still fits the new CALL-teacher targets slightly better (0.18491 versus0.19875 for matched CALL inputs; compact CALL0.19080). That weakens the case that the baseline itself is the principal problem. The solver audit instead finds a large avoidable approximation error. The staged CALL-residual learner is held for review; no learning run is being silently resumed.\n\n'
        'Interpretation detail: oracle profiles below append an optimal one-action continuation at final average beliefs. This is a specific playable suffix, not the realization-weighted average of every earlier suffix policy. Its residual gap need not equal that of an entirely averaged full-game solve. The separately recorded opponent-prefix security values confirm the large modified-solver failure without depending on this suffix-averaging detail. Whole-game replay is the next decision criterion.')
    folder=root/'half_exact_eval';folder.mkdir(exist_ok=True)
    atomic_json(root/'queue.json',dict(kind='running',stage='half_exact_eval',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    with (folder/'runner.log').open('a') as f:
        result=subprocess.run([sys.executable,'-u','scripts/run_pbs_half_exact_eval.py'],stdout=f,stderr=subprocess.STDOUT)
    atomic_json(root/'queue.json',dict(kind='complete' if result.returncode==0 else 'failed',stage='half_exact_eval',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    if '--detach' in sys.argv:
        with Path('artifacts/pbs_call_teacher_20261115/eval_queue.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
