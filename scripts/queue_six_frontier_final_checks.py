"""Final bounded distribution check and attack precision before the deadline."""
import fcntl,json,time,subprocess
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.queue_six_frontier_fit import run,DEADLINE

def main():
    while not any((OUT/p).exists() for p in ('stronger_teacher/complete.json','teacher_check_timeout.json')):
        if (OUT/'teacher_check_failed.json').exists() or DEADLINE-time.time()<1800:
            atomic(OUT/'final_checks_skipped.json',dict(reason='Teacher check did not finish in time'));return
        time.sleep(15)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stage=json.loads((OUT/'queue.json').read_text())['stage']
        if stage not in ('overnight_research_complete','overnight_followup_complete'):
            atomic(OUT/'final_checks_skipped.json',dict(stage=stage));return
        try:
            if DEADLINE-time.time()>3000:
                run('scripts.prepare_six_frontier_refit_test',[],'refit_distribution_selection',120)
                run('scripts.label_six_frontier',['label','--edges','65536','--updates','512','--batch','16',
                    '--inputs',str(OUT/'refit_test/inputs.pt'),'--reuse','--label-tag','refit_test'],'refit_distribution_labels',1200)
                run('scripts.score_six_frontier_holdout',['--test-tag','refit_test','--label-tag','refit_test'],
                    'refit_distribution_prediction_test',300)
            for tag in ('source','refit200'):
                if DEADLINE-time.time()<1800:break
                args=['score','--panel','N2','--games','192']
                if tag=='source':args+=['--prefix-tag','p6']
                else:args+=['--source',str(OUT/'branches/warm_refit/policy_2780'),'--tag','refit200','--prefix-tag','refit200']
                run('scripts.exact_six_frontier',args,f'{tag}_N2_192',max(300,int(DEADLINE-time.time()-600)))
        except subprocess.TimeoutExpired:
            atomic(OUT/'final_checks_timeout.json',dict(note='Saved labels and every completed residual path retained'))
        atomic(OUT/'queue.json',dict(stage='overnight_research_complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        failure=dict(stage='failed',task='final_checks',traceback=traceback.format_exc())
        atomic(OUT/'final_checks_failed.json',failure);atomic(OUT/'queue.json',failure);raise
