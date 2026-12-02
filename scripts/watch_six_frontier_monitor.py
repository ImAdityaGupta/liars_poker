"""Bounded laptop observer; never changes or launches GPU work."""
import argparse,json,time,urllib.request

def main(seconds,continue_after_selection=False):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen('http://localhost:18115/api',timeout=10) as f:r=json.load(f)
            status=r.get('status') or {};queue=r.get('queue') or {}
            print(json.dumps(dict(utc=r['utc'],stage=status.get('stage'),claim=status.get('last'),
                update=status.get('update'),target=status.get('target'),
                update_seconds=status.get('seconds') if status.get('stage')=='refit_branch' else None,
                labels=sum(q['completed'] for q in r.get('labels',[])),
                queue=queue.get('stage'),fits=len(r.get('fits',[])),
                disk_free_gib=round(r['disk_free_gib'],1))),flush=True)
            if queue.get('stage') in ('failed','overnight_study_complete','overnight_followup_complete','overnight_window_complete','overnight_research_complete'):return
            if r.get('matrix_selection') and not continue_after_selection:
                print(json.dumps(r['matrix_selection'],indent=2),flush=True);return
        except Exception as e:print(json.dumps(dict(observer_error=str(e))),flush=True)
        time.sleep(min(50,max(0,end-time.monotonic())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=7200)
    p.add_argument('--continue-after-selection',action='store_true');a=p.parse_args()
    main(a.seconds,a.continue_after_selection)
