"""Wait for the scoring lock, run one bounded teacher diagnostic, then exit."""
import fcntl,json,time,subprocess
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.queue_six_frontier_fit import run,DEADLINE

def main():
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=json.loads((OUT/'queue.json').read_text())
        resume=(previous['stage']=='stronger_teacher_check' and (OUT/'followup_queue_complete.json').exists())
        if previous['stage']!='overnight_followup_complete' and not resume:
            atomic(OUT/'teacher_check_skipped.json',dict(reason='Follow-up queue not complete',previous=previous));return
        if not resume:atomic(OUT/'followup_queue_complete.json',previous)
        if DEADLINE-time.time()<1500:
            atomic(OUT/'queue.json',dict(stage='overnight_window_complete',note='Insufficient time for optional teacher check'));return
        try:
            run('scripts.check_six_frontier_stronger_teacher',[],'stronger_teacher_check',min(1200,int(DEADLINE-time.time()-600)))
        except subprocess.TimeoutExpired:
            atomic(OUT/'teacher_check_timeout.json',dict(note='Saved per-claim diagnostic results retained'))
        atomic(OUT/'queue.json',dict(stage='overnight_research_complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        failure=dict(stage='failed',task='stronger_teacher_check',traceback=traceback.format_exc())
        atomic(OUT/'teacher_check_failed.json',failure);atomic(OUT/'queue.json',failure);raise
