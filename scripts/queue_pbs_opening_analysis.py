"""Finish the in-flight evaluation, run opening extraction, resume the learner.

The evaluation checkpoints before starting the next collection. If the learner
does not check PAUSE after evaluation, stop that new collection immediately;
never discard a previous round or an unfinished evaluation.
"""
import argparse,fcntl,json,os,shlex,signal,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
from scripts.queue_pbs_pairwise_matrix import resume_training,session_exists


def main(a):
    os.chdir('/root/liars_poker');out=Path('artifacts/pbs_opening_comparison_20261113');out.mkdir(exist_ok=True)
    train=Path(f'artifacts/pbs_strong_{a.arm}_20261112');pause=train/'PAUSE';pause.touch()
    if a.launch:
        name='pbs_opening_analysis'
        if session_exists(name):
            print('Already queued: '+name);return
        command=shlex.join([sys.executable,'-u',__file__,'--arm',a.arm,'--after-eval',str(a.after_eval)])
        command+=' >> '+shlex.quote(str(out/'supervisor.log'))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,'-c',os.getcwd(),command],check=True)
        print('Queued opening comparison after saved evaluation; training resumes afterward.');return
    atomic_json(out/'supervisor.json',dict(kind='waiting_for_saved_evaluation',arm=a.arm,round=a.after_eval))
    while True:
        status=json.loads((train/'status.json').read_text())
        if status['kind']=='paused':break
        summary=json.loads((train/'summary.json').read_text())
        if any(e['round']>=a.after_eval for e in summary.get('evaluations',[])):
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:argv=(proc/'cmdline').read_bytes().decode().split('\0')
                except (OSError,UnicodeError):continue
                if not argv or not Path(argv[0]).name.startswith('python'):continue
                if 'scripts/run_pbs_depth_learning.py' in argv and '--out' in argv and argv[argv.index('--out')+1]==str(train):
                    os.kill(int(proc.name),signal.SIGTERM)
            break
        time.sleep(1)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    error=None;code=None
    try:
        # Keep PAUSE present through the launcher's 30-second retry delay.
        # Otherwise an early diagnostic failure could wake the old supervisor
        # while the replacement supervisor is being started.
        for _ in range(65):
            if not session_exists(f'pbs_strong_{a.arm}'):break
            time.sleep(1)
        else:raise RuntimeError('Original learner supervisor did not exit')
        atomic_json(out/'supervisor.json',dict(kind='extracting',arm=a.arm,resume=True))
        with (out/'run.log').open('ab') as log:
            r=subprocess.run([sys.executable,'-u','scripts/analyze_pbs_opening_policies.py',
                '--figure','docs/figures/pbs55_opening_comparison_20261113.png',
                '--md','docs/experiments/showdown_rank6/2026-11-13_15-15-00_5v5_opening_policy_comparison.md'],stdout=log,stderr=log)
        code=r.returncode
        if code:raise RuntimeError(f'Opening analysis exit {code}')
    except Exception:error=traceback.format_exc()
    finally:
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close();pause.unlink(missing_ok=True)
        resume_training(a.arm,out,train,code,error)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',default='A');p.add_argument('--after-eval',type=int,default=13)
    p.add_argument('--launch',action='store_true')
    main(p.parse_args())
