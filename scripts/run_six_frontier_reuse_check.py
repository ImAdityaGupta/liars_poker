"""Replace the label worker only after a bounded reuse correctness/throughput test."""
import os,signal,subprocess,sys,time,json
from pathlib import Path
from scripts.pbs_six_frontier_study import OUT,ROOT,atomic

def main():
    workers=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.label_six_frontier' in cmd and b'label' in cmd:workers.append(int(path.parent.name))
    assert len(workers)<=1,workers
    for pid in workers:os.kill(pid,signal.SIGINT)
    for _ in range(60):
        if all(not Path(f'/proc/{pid}').exists() for pid in workers):break
        time.sleep(.5)
    assert all(not Path(f'/proc/{pid}').exists() for pid in workers),'Label worker did not exit'
    env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu');code=-1
    try:
        with (OUT/'reuse_check.log').open('wb') as f:
            code=subprocess.run([sys.executable,'-m','scripts.check_six_frontier_reuse'],cwd=ROOT,env=env,
                stdout=f,stderr=subprocess.STDOUT,timeout=900).returncode
    finally:
        batch=16;extra=[]
        if code==0:
            report=json.loads((OUT/'reuse_check.json').read_text());assert report['passed']
            best=[min([r for r in report['benchmark'] if r['last']==c],key=lambda r:r['seconds_per_label_512'])['batch'] for c in (16,28,44)]
            batch=min(best);extra=['--reuse']
        command=[sys.executable,'-m','scripts.label_six_frontier','label','--edges','65536','--updates','512',
            '--batch',str(batch),'--inputs',str(OUT/'inputs_expanded.pt'),*extra]
        with (OUT/'label_expanded.log').open('ab') as f:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        atomic(OUT/'reuse_launch.json',dict(check_exit=code,pid=child.pid,batch=batch,reuse=code==0,command=command))

if __name__=='__main__':main()
