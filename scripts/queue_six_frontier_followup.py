"""Optional sequential tests after the primary study; never overlaps its GPU work."""
import fcntl,json,time,traceback,subprocess
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.queue_six_frontier_fit import run,DEADLINE

def remaining():return DEADLINE-time.time()
OWNED=False

def main():
    global OWNED
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prior=json.loads((OUT/'queue.json').read_text())
        if prior['stage']!='overnight_study_complete':
            raise RuntimeError('Primary study did not finish successfully; no follow-up GPU work launched')
        OWNED=True
        atomic(OUT/'primary_queue_complete.json',prior)
        tasks=[]
        if remaining()>1800:
            label=OUT/'labels/e65536_u512_holdout/complete.json'
            if not label.exists():
                run('scripts.label_six_frontier',['label','--edges','65536','--updates','512','--batch','16',
                    '--inputs',str(OUT/'holdout/inputs.pt'),'--reuse','--label-tag','holdout'],'independent_test_labels',1800)
            if not (OUT/'holdout/result.json').exists():
                run('scripts.score_six_frontier_holdout',[],'independent_prediction_test',600)
            tasks.append('independent_prediction_test')
        source=OUT/'branches/warm_refit/policy_2780'
        if source.exists():
            common=['--source',str(source),'--tag','refit200','--prefix-tag','refit200']
            if remaining()>2700:
                run('scripts.exact_six_frontier',['score','--panel','source2580','--games','128',*common],
                    'refit200_source2580_128',max(900,int(remaining())))
                tasks.append('refit200_source2580_128')
            # A matched target count is preferred, but every completed IID draw
            # is saved independently if either task exceeds the time available.
            if remaining()>3600:
                run('scripts.exact_six_frontier',['score','--panel','N2','--games','128','--prefix-tag','p6'],
                    'source_N2_128',max(900,int(remaining())))
                tasks.append('source_N2_128')
                if remaining()>1500:
                    run('scripts.exact_six_frontier',['score','--panel','N2','--games','128',*common],
                        'refit200_N2_128',max(900,int(remaining())))
                    tasks.append('refit200_N2_128')
        atomic(OUT/'queue.json',dict(stage='overnight_followup_complete',completed=tasks,
            remaining_hours=remaining()/3600,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':
    try:main()
    except subprocess.TimeoutExpired:
        atomic(OUT/'queue.json',dict(stage='overnight_window_complete',note='Time limit reached; completed residual records and labels retained.',
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except Exception:
        failure=dict(stage='failed',traceback=traceback.format_exc())
        atomic(OUT/'followup_failed.json',failure)
        if OWNED:atomic(OUT/'queue.json',failure)
        raise
