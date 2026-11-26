"""Publish the final finite-study result; no training or VM control."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def main():
    root=Path('artifacts/pbs_call_teacher_20261115');folder=root/'half_exact_eval'
    paths=['scripts/run_pbs_half_exact_eval.py','scripts/pbs_half_exact_search.py','scripts/pbs_half_oracle_audit.py',
        'scripts/pbs_simple_leaf_search.py','scripts/pbs_broad_avg.py','scripts/pbs_baseline_learning.py',
        'scripts/pbs_call_depth.py','scripts/pbs69_claim_order_eval.py','scripts/pbs_hybrid_rollout_controls.py']
    atomic_json(folder/'manifest.json',dict(seed=161637,updates=512,games_per_seat=64,
        policy='ExactHalfSearch, alpha=.5, no neural inference,4/2/4/terminal horizon',
        control='hybrid152k, independent1024/4096 rollout controls,unit coefficients',
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}))
    while True:
        p=folder/'results.json'
        if p.exists() and json.loads(p.read_text()).get('complete'):break
        s=folder/'status.json'
        if s.exists() and json.loads(s.read_text()).get('kind')=='failed':return
        time.sleep(20)
    subprocess.run([sys.executable,'scripts/publish_pbs_call_teacher_review.py'],check=True)
    subprocess.run([sys.executable,'scripts/plot_pbs_call_teacher_study.py'],check=True)
    atomic_json(root/'published.json',dict(complete=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))


if __name__=='__main__':
    if '--detach' in sys.argv:
        with Path('artifacts/pbs_call_teacher_20261115/finalizer.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
