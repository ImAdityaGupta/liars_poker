"""Local scheduled Codex follow-ups for the user-authorized hybrid screen.

Runs no training on the laptop. Uses normal Codex resume/approval handling,
never edits Codex databases or authentication, and never bypasses sandboxing.
Requires the laptop to remain awake. STOP_REVIEW disables future checks.
"""
import argparse,json,os,subprocess,time
from pathlib import Path


def main(a):
    out=a.workspace/'artifacts/cfr69_hybrid_screen_reviews';out.mkdir(parents=True,exist_ok=True)
    def status(**kw):
        (out/'watcher.json').write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),**kw),indent=2))
    status(status='scheduled',first_check_seconds=a.delay,thread=a.thread)
    deadline=time.time()+4*3600;next_check=time.time()+a.delay;checks=0
    while time.time()<deadline and checks<6:
        if (out/'STOP_REVIEW').exists():status(status='stopped_by_request');return
        if time.time()<next_check:time.sleep(min(30,next_check-time.time()));continue
        cmd=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-p','19239','-o','BatchMode=yes',
             '-o','ConnectTimeout=15','root@175.155.64.241',
             'cat /root/liars_poker/artifacts/cfr69_hybrid_screen_20261026/status.json']
        try:
            check=subprocess.run(cmd,capture_output=True,text=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
            remote=json.loads(check.stdout)
        except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
            status(status='retrying_status',error=repr(exc));next_check=time.time()+300;continue
        checks+=1;label=f'review_{checks:02d}'
        prompt=f'''Scheduled follow-up requested by the user for the hybrid recipe screen. Continue this thread's work, respecting any newer user direction (especially any pause/cancel). Do not restart the experiment or spawn another monitor.
Read REMOTE_EXPERIMENTS.md and docs/experiments/69_claim/2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md.
VM root: /root/liars_poker/artifacts/cfr69_hybrid_screen_20261026; dashboard localhost:18798. Last watcher status: {json.dumps(remote)}.
Read progress, logs and completed results. Fix concrete failures if needed, check GPU throughput, and update the experiment MD with measured results and interpretation. Do not delete historical artifacts. Original hybrid trainer is safely paused at 3154.
When the bounded screen completes, compare paired own-fresh-D1 changes against its control. Confirm a promising candidate on independent 524288 deals before extending; if no credible signal, say so and choose a justified next experiment within the approved plan. Preserve the immutable source checkpoint. Keep follow-up work on the VM, not laptop. No new VM rental. Keep this review concise; do not wait idle for the whole queue. Log your decision to artifacts/cfr69_hybrid_screen_reviews/{label}_decision.md, and report a short update in chat.
This is check {checks} of at most 6 within four hours. To cancel further scheduled reviews, create artifacts/cfr69_hybrid_screen_reviews/STOP_REVIEW. This watcher is already installed; do not create another.'''
        status(status='review_running',check=checks,remote=remote)
        command=['powershell.exe','-NoProfile','-File',str(a.codex),'exec','resume',a.thread,'-',
                 '--json','--output-last-message',str(out/f'{label}_message.md')]
        with (out/f'{label}.jsonl').open('w',encoding='utf-8') as log, (out/f'{label}.stderr').open('w',encoding='utf-8') as err:
            completed=subprocess.run(command,input=prompt,text=True,encoding='utf-8',cwd=a.workspace,
                                     stdout=log,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
        status(status='review_completed' if completed.returncode==0 else 'review_failed',check=checks,returncode=completed.returncode)
        # Serialized reviews; a thread lock or unavailable approval does not
        # cause parallel workers or a tight retry loop.
        next_check=time.time()+(1200 if completed.returncode==0 else 300)
    status(status='schedule_finished',checks=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--thread',required=True);p.add_argument('--codex',type=Path,required=True)
    p.add_argument('--delay',type=int,default=1200);main(p.parse_args())
