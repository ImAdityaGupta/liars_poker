"""CPU-only publication validation and distribution audit after the GPU branch."""
import argparse,json,os,subprocess,sys,time,traceback
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

def main():
    branch=OUT/'branches/warm_refit';deadline=time.time()+4*3600
    while not (branch/'complete.json').exists():
        q=json.loads((OUT/'queue.json').read_text())
        if q['stage']=='failed':raise RuntimeError('GPU queue failed; no CPU follow-up launched')
        if time.time()>deadline:raise TimeoutError('Branch publication did not arrive in four hours')
        time.sleep(20)
    source=branch/'policy_2780'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    commands=[['scripts.inspect_six_frontier_publication',str(source)]]
    if not (OUT/'refit_collection/collection.json').exists():
        commands.append(['scripts.pbs_six_frontier_study','collect','--source',str(source),
            '--collection-tag','refit_collection','--games','32768','--per-hand','128','--save-groups','32'])
    commands.append(['scripts.compare_six_frontier_distribution'])
    for cmd in commands:
        subprocess.run([sys.executable,'-m',*cmd],cwd=ROOT,env=env,check=True,timeout=900)
    atomic(OUT/'cpu_followup_complete.json',dict(cuda=False,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        receipt=OUT/'cpu_followup_launch.json'
        if receipt.exists():raise RuntimeError('CPU follow-up already launched; inspect its state')
        with (OUT/'cpu_followup.log').open('ab',buffering=0) as f:
            child=subprocess.Popen([sys.executable,'-m','scripts.follow_six_frontier_publication'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        result=dict(pid=child.pid,cuda=False,wait_for='branch complete');atomic(receipt,result);print(json.dumps(result))
    else:
        try:main()
        except Exception:
            atomic(OUT/'cpu_followup_failed.json',dict(traceback=traceback.format_exc()));raise
