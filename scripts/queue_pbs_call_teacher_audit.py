"""Continue only the independent preparation and a finite oracle audit."""
import json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
from scripts.pbs_call_teacher_research import append_report


def main():
    root=Path('artifacts/pbs_call_teacher_20261115')
    def status(kind,stage):atomic_json(root/'queue.json',dict(kind=kind,stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    status('running','preparation')
    while not (root/'preparation/results.json').exists():
        if (root/'preparation/failed.json').exists():status('failed','preparation');return
        time.sleep(10)
    folder=root/'oracle_modes';folder.mkdir(exist_ok=True);status('running','oracle_modes')
    with (folder/'runner.log').open('a') as f:
        result=subprocess.run([sys.executable,'-u','scripts/probe_pbs_half_oracle_modes.py'],stdout=f,stderr=subprocess.STDOUT)
    status('ready_for_learning_review' if result.returncode==0 else 'failed','oracle_modes')


if __name__=='__main__':
    if '--detach' in sys.argv:
        append_report('The explicit-game gate stopped at last=13, actor=P1, 2048 updates because a per-hand parity check reached 0.000330 (threshold 0.0001). No learning was launched. The first completed roots already show very large restricted-game gaps for modified CFR-AVG, which numerical parity at this scale cannot explain. Near-tied continuation actions can change the other player\'s hand values while preserving the scalar EV; the next audit records both and gates scalar EV separately.\n\n'
            'Independent ordinary-CFR+ CALL teacher preparation is running (PID2400). Next: compare modified CFR-AVG, a linear-regret variant, current-belief oracle solving and exact average-belief continuation reweighting on three real PBSs and seat mirrors. Six tiny correctness tests pass, including exact-average continuation values against an explicitly expanded tree.\n\n'
            'ReBel Appendix I explicitly describes the finite-difference shortcut as empirical, without a general depth-limited convergence guarantee: [paper](https://arxiv.org/pdf/2007.13544). We must separate a payoff-model issue from failure of this shortcut before training further.')
        with Path('artifacts/pbs_call_teacher_20261115/audit_queue.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
