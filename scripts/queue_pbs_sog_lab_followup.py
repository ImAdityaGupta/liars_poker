"""Sequential finite GPU studies after the current candidate scoring panel."""
import argparse,json,os,subprocess,sys,time,traceback,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    with (OUT/'followup_queue.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def main(a):
    if a.launch:
        with (OUT/f'followup_queue_{a.queue}.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,'--wait-pid',str(a.wait_pid),'--queue',a.queue,'--resume-pid',str(a.resume_pid)],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    dependency=None
    cmdline=Path(f'/proc/{a.wait_pid}/cmdline')
    if cmdline.exists():
        args=cmdline.read_bytes().decode().split('\0')
        if '--queue' in args:dependency=OUT/f'followup_queue_{args[args.index("--queue")+1]}.log'
    deadline=time.monotonic()+10800
    while Path(f'/proc/{a.wait_pid}').exists():
        if time.monotonic()>deadline:raise TimeoutError('Predecessor did not finish within three hours; no competing work launched')
        time.sleep(5)
    if dependency is not None:
        records=[]
        for line in dependency.read_text().splitlines():
            try:records.append(json.loads(line))
            except json.JSONDecodeError:pass
        if not records or records[-1].get('stage')!='complete':
            raise RuntimeError(f'Predecessor did not complete successfully: {dependency}; no follow-up launched')
    for tag in ('small_211101','large_211101'):
        rows=[json.loads(v) for v in (OUT/'evaluations'/tag/'evaluations.jsonl').read_text().splitlines()]
        assert any(v['opponent']=='D1' for v in rows),'Evaluation incomplete; inspect before proceeding'
    tasks={
        'data':[('expand_pbs_sog_lab_data.py',[]),('screen_pbs_sog_outputs.py',[]),('probe_pbs_sog_neural_teachers.py',[])],
        'coverage':[('audit_pbs_sog_counterfactual_coverage.py',[]),('run_pbs_sog_simultaneous_pilot.py',[])],
        'covered_eval':[('screen_pbs_sog_seat_augmentation.py',[]),('fit_pbs_sog_query_coverage.py',[]),('evaluate_pbs_sog_learning_lab.py',['--models','small_expanded_211101,small_coverage_211101','--d1-only'])],
        'raw_fitting':[('screen_pbs_sog_raw_loss.py',[])],
        'avg_probe':[('probe_pbs_sog_avg_teachers.py',[])],
        'value_probe':[('probe_pbs_sog_value_consistency.py',[])],
        'envelope_fit':[('probe_pbs_sog_value_consistency.py',[]),('screen_pbs_sog_envelope_fit.py',['--weights','0.1','--steps','4']),('screen_pbs_sog_envelope_fit.py',[])],
        'floor_eval':[('evaluate_pbs_sog_learning_lab.py',['--models','small_coverage_211101','--call-floor','--d1-only'])],
        'cycles_smoke':[('run_pbs_sog_small_cycles.py',['--initial','small_coverage_211101','--tag','cycles_smoke','--cycles','1','--games','1','--labels','32','--fit-steps','16','--opening-updates','32','--updates','16','--teacher-updates','16','--d1-games','1'])],
        'structured_fit':[('fit_pbs_sog_call_floor.py',[]),('screen_pbs_sog_matrix_fit.py',[])],
        'envelope_weak':[('screen_pbs_sog_envelope_fit.py',['--weights','0.001'])],
        'structured_eval':[('evaluate_pbs_sog_learning_lab.py',['--models','small_floorfit_211101','--call-floor','--d1-only']),('evaluate_pbs_sog_learning_lab.py',['--models','matrix_4000_211101','--d1-only'])],
        'choice_fit':[('screen_pbs_sog_matrix_fit.py',['--choice'])],
        'cycles_constrained':[('run_pbs_sog_small_cycles.py',['--initial','small_floorfit_211101','--tag','cycles_floor','--call-floor','--cycles','2','--games','6','--labels','1024'])],
        'structural':[('probe_pbs_sog_choice_oracle.py',[]),('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101','--explicit-choice','--d1-only']),('evaluate_pbs_sog_learning_lab.py',['--models','call_direct','--extra-edges','16384','--d1-only'])],
        'last_claim':[('run_pbs_last_claim_learning.py',['--steps','2048','--games','128'])],
        'range_summary':[('probe_pbs_sog_range_mixture.py',[]),('evaluate_pbs_sog_learning_lab.py',['--models','small_coverage_211101','--call-floor','--range-alpha','0.5','--bound-mode','mean_cf','--d1-only']),('evaluate_pbs_sog_learning_lab.py',['--models','call_direct','--range-alpha','0.5','--bound-mode','mean_cf','--d1-only'])],
        'messages':[('screen_pbs_sog_hand_messages.py',[])],
        'coherent_followup':[
            ('prepare_pbs_sog_simple_matrices.py',[]),
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_prior_raise,matrix_choice_zero','--explicit-choice','--d1-only']),
            ('screen_pbs_sog_compact_matrix.py',[]),
            ('probe_pbs_sog_closed_tails.py',[]),
        ],
        'interior_audit':[
            ('audit_pbs_sog_interior_targets.py',[]),
            ('probe_pbs_sog_choice_oracle.py',['--algorithms','explicit_leaf_cfr,greedy_average','--budgets','512','2048']),
            ('calibrate_pbs_sog_hybrid_d1.py',[]),
        ],
        'choice_speed':[
            ('benchmark_pbs_sog_fast_choice.py',[]),
            ('probe_pbs_sog_matrix_teacher_budget.py',[]),
        ],
        'bayesian_capacity':[
            ('screen_pbs_sog_bayesian_matrix.py',[]),
        ],
        'mixed_teachers':[
            ('benchmark_pbs_sog_mixed_roots.py',[]),
        ],
        'evening_gates':[
            ('diagnose_pbs_sog_inference_parity.py',[]),
            ('screen_pbs_sog_hand_messages.py',[]),
            ('calibrate_pbs_sog_hybrid_d1.py',['--games','256']),
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_cycles_mixed_smoke','--cycles','1','--games','1','--labels','32','--fit-steps','16','--opening-updates','32','--updates','16','--teacher-updates','16','--d1-games','1','--batch','8','--mixed-span','8']),
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_cycles_mixed_resume_smoke','--from-checkpoint','matrix_cycles_mixed_smoke/checkpoint.pt','--cycles','1','--games','1','--labels','32','--fit-steps','16','--opening-updates','32','--updates','16','--teacher-updates','16','--d1-games','1','--batch','8','--mixed-span','8']),
        ],
        'stable_confirmation':[
            ('prepare_pbs_sog_cycle_candidates.py',[]),
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101,matrix_cycle02_211121','--explicit-choice','--d1-only','--d1-games','128']),
            ('evaluate_pbs_sog_learning_lab.py',['--models','call_direct','--d1-only','--d1-games','128']),
        ],
        'compact_memory':[
            ('run_pbs_last_claim_learning.py',['--memory','2','--methods','rm','--steps','512','--games','2048','--mixture-members','0','--max-seconds-per-update','1.0']),
            ('prepare_pbs_sog_markov_matrices.py',['--methods','rm_1']),
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_markov_rm_1','--explicit-choice','--d1-only']),
        ],
        'matrix_scale':[
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_adaptive_smoke','--cycles','1','--games','1','--labels','32','--fit-steps','16','--opening-updates','32','--updates','16','--teacher-updates','16','--teacher-gap','0.01','--teacher-max-updates','32','--d1-games','1','--batch','8','--mixed-span','8']),
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_cycles_mixed_large','--from-checkpoint','matrix_cycles/checkpoint.pt','--cycles','1','--games','12','--labels','4096','--fit-steps','4000','--teacher-updates','128','--teacher-gap','0.01','--teacher-max-updates','256','--d1-games','128','--batch','64','--mixed-span','8']),
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101','--explicit-choice','--d1-only','--d1-games','256']),
        ],
        'coherent_depth':[
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101','--explicit-choice','--extra-edges','16384','--d1-only','--d1-games','32']),
        ],
        'shared_payoff':[
            ('screen_pbs_sog_shared_payoff.py',[]),
            ('evaluate_pbs_sog_learning_lab.py',['--models','shared_payoff_w32','--explicit-choice','--d1-only']),
        ],
        'matrix_learning':[
            ('evaluate_pbs_sog_learning_lab.py',['--models','call_direct','--d1-only','--d1-games','128']),
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_batch_gate','--batch-gate']),
            ('run_pbs_sog_matrix_cycles.py',['--tag','matrix_cycles_smoke','--cycles','1','--games','1','--labels','32','--fit-steps','16','--opening-updates','32','--updates','16','--teacher-updates','16','--d1-games','1','--batch','8']),
            ('run_pbs_sog_matrix_cycles.py',[]),
        ],
        'compact_recovery':[
            ('run_pbs_last_claim_learning.py',['--tag','last_claim_v2','--steps','2048','--games','128']),
            ('probe_pbs_sog_range_mixture.py',[]),
            ('evaluate_pbs_sog_learning_lab.py',['--models','small_coverage_211101','--call-floor','--range-alpha','0.5','--bound-mode','mean_cf','--d1-only']),
            ('evaluate_pbs_sog_learning_lab.py',['--models','call_direct','--range-alpha','0.5','--bound-mode','mean_cf','--d1-only']),
            ('screen_pbs_sog_hand_messages.py',[]),
        ],
        'choice_confirm':[
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101','--explicit-choice','--d1-only','--d1-games','128','--tag-suffix','_confirm128','--extend-from','matrix_choice_4000_211101_explicit']),
            ('evaluate_pbs_sog_learning_lab.py',['--models','matrix_choice_4000_211101','--d1-only']),
        ],
    }[a.queue]
    for script,args in tasks:
        log(stage='child_start',script=script,args=args)
        with (OUT/(script+'.log')).open('a') as f:r=subprocess.run([sys.executable,'-u','scripts/'+script,*args],stdout=f,stderr=f)
        if r.returncode:raise RuntimeError(f'{script} exit {r.returncode}; follow-up stopped')
        log(stage='child_complete',script=script)
    log(stage='complete')
    if a.resume_pid:
        args=Path(f'/proc/{a.resume_pid}/cmdline').read_bytes().decode().split('\0')
        assert '--queue' in args and args[args.index('--queue')+1]=='last_claim','Unexpected process; refuse resume'
        os.kill(a.resume_pid,signal.SIGCONT)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--wait-pid',type=int,required=True)
    p.add_argument('--resume-pid',type=int,default=0)
    p.add_argument('--queue',choices=['data','coverage','covered_eval','raw_fitting','avg_probe','value_probe','envelope_fit','floor_eval','cycles_smoke','structured_fit','envelope_weak','structured_eval','choice_fit','cycles_constrained','structural','last_claim','range_summary','messages','choice_confirm','coherent_followup','matrix_learning','compact_recovery','interior_audit','choice_speed','bayesian_capacity','mixed_teachers','evening_gates','stable_confirmation','matrix_scale','compact_memory','coherent_depth','shared_payoff'],default='data')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
