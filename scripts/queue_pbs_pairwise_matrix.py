"""Durable finite evaluation queue, then restart the exact saved learner.

Runs in its own tmux session. A clean learner PAUSE releases the shared GPU
lock. Evaluation failures are recorded; training still resumes, so neither
machine is stranded overnight by a failed optional match.
"""
import argparse,json,os,shlex,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def session_exists(name):
    # tmux otherwise treats this as a prefix: the dashboard falsely kept the
    # completed learner "alive" and prevented both overnight resumptions.
    return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0


def resume_training(arm,out,training,returncode,error):
    try:
        reference=('artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00152000i/average_policy'
                   if arm=='A' else 'artifacts/reference_hybrid152k/average_policy')
        name=f'pbs_strong_{arm}'
        for _ in range(60):
            if not session_exists(name):break
            time.sleep(1)
        else:raise RuntimeError('Original training supervisor unexpectedly still alive')
        command=[sys.executable,'-u','scripts/launch_pbs_depth_learning.py','--out',str(training),'--arm',arm,
            '--opponent',reference,'--coefficients','artifacts/pbs_depth_coefficients.json','--strong']
        shell=shlex.join(command)+' >> '+shlex.quote(str(training/'supervisor.log'))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,'-c',os.getcwd(),shell],check=True)
        atomic_json(out/'supervisor.json',dict(kind='training_resumed',evaluation_returncode=returncode,error=error,
            session=name,complete=error is None,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    except Exception:
        atomic_json(out/'supervisor.json',dict(kind='resume_failed',evaluation_returncode=returncode,
            error=error,resume_error=traceback.format_exc(),resume=True))
        raise


def main(a):
    os.chdir('/root/liars_poker')
    base=Path('artifacts/pbs_pairwise_matrix_20261113');out=base/a.arm;out.mkdir(parents=True,exist_ok=True)
    training=Path(f'artifacts/pbs_strong_{a.arm}_20261112');pause=training/'PAUSE'
    if a.launch:
        pause.touch();(training/'pairwise_diagnostic_path.txt').write_text(str(out))
        name=f'pbs_pairwise_{a.arm}'
        if session_exists(name):
            print('Already queued: '+name);return
        cmd=shlex.join([sys.executable,'-u',__file__,'--arm',a.arm])+' >> '+shlex.quote(str(out/'supervisor.log'))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',name,'-c',os.getcwd(),cmd],check=True)
        print(json.dumps(dict(queued=True,arm=a.arm,clean_pause=True,training_resume=True)));return
    import fcntl
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    if a.resume_only:
        # Recovery runs no evaluations and cannot replace an active worker.
        assert json.loads((out/'results.json').read_text())['complete']
        assert json.loads((training/'status.json').read_text())['kind']=='paused'
        assert not session_exists(f'pbs_strong_{a.arm}')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pause.unlink(missing_ok=True)
        resume_training(a.arm,out,training,0,None)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        return
    atomic_json(out/'supervisor.json',dict(kind='waiting_for_clean_training_pause',training=str(training),resume=True))
    fcntl.flock(lock,fcntl.LOCK_EX)
    error=None;returncode=None
    try:
        assert pause.exists(),'Pause marker unexpectedly cleared'
        status=json.loads((training/'status.json').read_text())
        assert status['kind']=='paused',('Learner did not finish cleanly',status['kind'])
        atomic_json(out/'supervisor.json',dict(kind='evaluating',paused_round=status['round'],resume=True))
        with (out/'run.log').open('ab') as f:
            # Cheap independent CPU checks precede full-size GPU scoring gates.
            check=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_pbs_pairwise_matrix.py'],stdout=f,stderr=f)
            if check.returncode:raise RuntimeError('Pairwise correctness tests failed')
            result=subprocess.run([sys.executable,'-u','scripts/run_pbs_pairwise_matrix.py','--arm',a.arm],stdout=f,stderr=f)
            returncode=result.returncode
            if returncode:raise RuntimeError(f'Pairwise evaluator exit {returncode}; see run.log')
    except Exception:error=traceback.format_exc()
    finally:
        atomic_json(out/'supervisor.json',dict(kind='resuming_training',returncode=returncode,error=error,resume=True))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        # Remove only our transient pause request, never an experiment artifact.
        pause.unlink(missing_ok=True)
        resume_training(a.arm,out,training,returncode,error)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--launch',action='store_true');mode.add_argument('--resume-only',action='store_true')
    main(p.parse_args())
