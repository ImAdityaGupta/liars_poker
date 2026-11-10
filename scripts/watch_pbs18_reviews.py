"""Bounded local Codex reviews of the authorized PBS run every thirty minutes.

Uses the supported exec/resume CLI with workspace-write and automatic review.
No credential copying, no training locally, no sandbox bypass. Laptop must
remain awake and connected. Create STOP_REVIEW to cancel future reviews.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time


REMOTE_ROOT='/root/liars_poker/artifacts/pbs18_20261103/iterative'
REPORT='docs/experiments/showdown_rank6/2026-11-03_05-50-19_pbs18_iterative_value_training.md'


def stamp(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()


def remote_read(workspace,remote_command):
    # Repository instructions require reading this before every SSH operation.
    (workspace/'REMOTE_EXPERIMENTS.md').read_text(encoding='utf-8')
    cmd=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-p','29368','-o','BatchMode=yes',
         '-o','ConnectTimeout=20','root@ssh3.vast.ai',remote_command]
    result=subprocess.run(cmd,capture_output=True,text=True,timeout=40,
                          creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode:raise RuntimeError(f'SSH status failed ({result.returncode}): {result.stderr[-500:]}')
    return result.stdout


def remote_status(workspace):
    return json.loads(remote_read(workspace,'cat '+REMOTE_ROOT+'/status.json'))


def command(a,message_path):
    # Invoke the npm entrypoint directly. PowerShell -File failed on stdin '-'
    # before Codex started, despite its --help probe succeeding.
    return [str(a.node),str(a.codex_js),'exec','--approve-for-me',
            'resume',a.thread,'-','--json','--output-last-message',str(message_path)]


def main(a):
    out=a.workspace/'artifacts/pbs18_20261103/reviews';out.mkdir(parents=True,exist_ok=True)
    if a.probe:
        result=remote_status(a.workspace)
        cmd=[str(a.node),str(a.codex_js),'exec','--sandbox','read-only','-c','approval_policy=never',
             '--ephemeral','--json','--output-last-message',str(out/'launcher_probe.md'),'-']
        check=subprocess.run(cmd,input='Launcher integration test. Reply exactly PBS_REVIEW_LAUNCH_OK. Do not use tools or change anything.',
                             capture_output=True,text=True,encoding='utf-8',cwd=a.workspace,timeout=120,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        (out/'launcher_probe.jsonl').write_text(check.stdout,encoding='utf-8')
        (out/'launcher_probe.stderr').write_text(check.stderr,encoding='utf-8')
        if check.returncode:raise RuntimeError(check.stderr)
        if (out/'launcher_probe.md').read_text(encoding='utf-8').strip()!='PBS_REVIEW_LAUNCH_OK':
            raise RuntimeError('Actual model invocation did not return the expected probe response')
        print(json.dumps(dict(probe='passed',thread=a.thread,remote_kind=result.get('kind'),
                              review_interval_seconds=a.interval,hours=a.hours)));return
    # A Windows file lock prevents duplicate watchers for this experiment.
    import msvcrt
    lock=(out/'watcher.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    started=time.time();deadline=started+a.hours*3600;next_check=started+a.first_delay
    # Preserve old review evidence across restarts.
    checks=max([int(p.stem.split('_')[1]) for p in out.glob('review_*_prompt.txt')]+[0])

    def status(state,**fields):
        row=dict(status=state,pid=os.getpid(),thread=a.thread,updated_utc=stamp(time.time()),
                 deadline_utc=stamp(deadline),next_check_utc=stamp(next_check),checks=checks,**fields)
        temp=out/'watcher.json.tmp';temp.write_text(json.dumps(row,indent=2));temp.replace(out/'watcher.json')
        print(json.dumps(row),flush=True)

    status('scheduled')
    while next_check<=deadline:
        if time.time()>deadline:break
        if (out/'STOP_REVIEW').exists():status('stopped_by_request');return
        if time.time()<next_check:
            time.sleep(min(15,next_check-time.time()));continue
        scheduled=next_check;checks+=1;label=f'review_{checks:02d}';remote=None;error=None
        try:
            remote=remote_status(a.workspace)
            (out/f'{label}_events.jsonl').write_text(remote_read(a.workspace,'tail -n 400 '+REMOTE_ROOT+'/events.jsonl'),encoding='utf-8')
            (out/f'{label}_resources.txt').write_text(remote_read(a.workspace,
                'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h /root/liars_poker'),encoding='utf-8')
        except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:error=str(exc)
        prompt=f'''User-authorized scheduled PBS18 review, check {checks}, every30 minutes overnight. Continue this conversation, respecting newer user directions. This watcher already exists; do not create another. Keep this review concise and do not wait idle for training to finish.

The user explicitly asked to replace read-only reviews with continuations that let you keep working. Continue the already-authorized PBS18 experiment: inspect results, diagnose and fix concrete issues, run necessary checks on the research GPU and resume authorized work as appropriate. Normal automatic approval review and workspace-write sandboxing apply; never bypass them. Read AGENTS.md, REMOTE_EXPERIMENTS.md and {REPORT} first. The watcher fetched initial evidence in artifacts/pbs18_20261103/reviews/{label}_events.jsonl and {label}_resources.txt in that same reviews folder. Latest observed status: {json.dumps(remote)}. Watcher connectivity error, if any: {error}. Confirm current state yourself before any VM mutation.

Review actual new results: training and held-out error by claim, fresh search-distribution error, whole-game exact BR gaps at matching hidden seed counts, accepted labels and teacher retries, stage timings and GPU utilization. Distinguish pilot/smoke results from the full run. Decide what the evidence says about coverage, value learning versus search/handoff. Update the experiment MD with measured numbers, interpretation and any changes. Return a concise Markdown review; the watcher saves your final response too.

Fix genuine crashes or bottlenecks within the authorized experiment, preserving completed data and testing changes. Before scientific-setting changes, distinguish a bug from a deliberate experiment choice and document the rationale; broader new experiments remain proposals for the user. Do not rent/stop/destroy VMs, delete artifacts, run training on the laptop or touch5v5. Do not extend beyond the approved initial fit plus three refinement rounds. If complete, summarize results; the watcher stops automatically after this review. If the user has paused/cancelled this review schedule, begin your final answer with STOP_SCHEDULE and briefly acknowledge that direction.

These are serialized continuations for at most8 hours. Normal account usage and approval checks apply. Stop and explain any approval rejection rather than bypassing it. The watcher captures your final response and tool-event log locally. Do not create another scheduler.'''
        (out/f'{label}_prompt.txt').write_text(prompt,encoding='utf-8')
        status('review_running',remote=remote,connectivity_error=error)
        try:
            with (out/f'{label}.jsonl').open('w',encoding='utf-8') as log,(out/f'{label}.stderr').open('w',encoding='utf-8') as err:
                result=subprocess.run(command(a,out/f'{label}_message.md'),input=prompt,text=True,
                    encoding='utf-8',cwd=a.workspace,stdout=log,stderr=err,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            status('review_completed' if result.returncode==0 else 'review_failed',returncode=result.returncode)
            message_path=out/f'{label}_message.md'
            if result.returncode==0 and message_path.exists():
                review=message_path.read_text(encoding='utf-8')
                with (out/'overnight_reviews.md').open('a',encoding='utf-8') as f:
                    f.write('\n\n## '+label+' — '+stamp(time.time())+'\n\n'+review+'\n')
                if review.lstrip().startswith('STOP_SCHEDULE'):
                    status('stopped_by_user_direction');return
            if result.returncode==0 and remote and remote.get('kind')=='complete':
                status('experiment_review_complete');return
        except OSError as exc:status('review_launch_failed',error=str(exc))
        next_check=scheduled+a.interval
        while next_check<=time.time():next_check+=a.interval
        status('scheduled')
    status('schedule_finished')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--thread',required=True);p.add_argument('--node',type=Path,required=True)
    p.add_argument('--codex-js',type=Path,required=True)
    p.add_argument('--interval',type=int,default=1800);p.add_argument('--hours',type=float,default=8)
    p.add_argument('--first-delay',type=int,default=1800)
    p.add_argument('--probe',action='store_true');main(p.parse_args())
