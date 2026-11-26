"""After the bounded diagnostic, run memory/workflow gates sequentially."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_repair_20261120');OUT.mkdir(parents=True,exist_ok=True)


def note(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    (OUT/'gate_queue.json').write_text(json.dumps(v,indent=2));print(json.dumps(v),flush=True)


def run(cmd,label,timeout):
    note(stage=label,command=cmd)
    with (OUT/(label+'.log')).open('a') as f:
        child=subprocess.Popen([sys.executable,'-u',*cmd],stdout=f,stderr=subprocess.STDOUT)
        note(stage=label,pid=child.pid)
        try:child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise RuntimeError(f'{label} exceeded its bounded gate budget; partial files retained')
        if child.returncode:raise RuntimeError(f'{label} failed, exit {child.returncode}')


def main(a):
    note(stage='waiting_for_diagnostic',wait_pid=a.wait_pid)
    while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    manifest=json.loads((OUT/'handoff_manifest.json').read_text())
    records=json.loads((OUT/'diagnostic_results.json').read_text())['rows']
    done={(r['index'],r['arm']) for r in records}
    initial=('half512','half2048','half_avg512','neural512','neural2048','neural_avg512','neural_avg2048','protect512','full512')
    if not all((i,arm) in done for i in manifest['diagnostic_indices'] for arm in initial):
        raise RuntimeError('Diagnostic did not finish successfully')
    run(['scripts/run_pbs_repair_diagnostic.py','--indices','pilot','--arms','half_floor10,half_floor50'],
        'belief_sensitivity',600)
    run(['-m','pytest','tests/test_pbs_repair_search.py','tests/test_pbs_repair_campaign.py','-q','--junitxml='+str(OUT/'final_correctness.xml')],
        'correctness',300)
    if a.reuse_memory_probe:
        assert json.loads((OUT/'opening_probe_8192_0.json').read_text())['passed']
    else:run(['scripts/probe_pbs_repair_opening.py','--chunk','8192'], 'opening_memory',600)
    # Expensive production phases are not authorized by a silent gate timeout:
    # the coordinator leaves a visible failure rather than running another job.
    run(['scripts/run_pbs_repair_campaign.py','--name','workflow_smoke','--games','1',
         '--updates','8','--opening-updates','8','--growth-ratio','0.02','--allow-smoke-source-update'], 'workflow_smoke',1200)
    note(stage='gates_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);p.add_argument('--launch',action='store_true')
    p.add_argument('--reuse-memory-probe',action='store_true');a=p.parse_args()
    if a.launch:
        with (OUT/'gate_coordinator.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--wait-pid',str(a.wait_pid),*(['--reuse-memory-probe'] if a.reuse_memory_probe else [])],stdout=f,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)))
    else:
        try:main(a)
        except Exception:note(stage='failed',error=traceback.format_exc());raise
