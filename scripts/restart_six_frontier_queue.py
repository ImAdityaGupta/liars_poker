"""Replace the waiting supervisor while leaving its active label child intact."""
import os,sys,signal,time,subprocess,json
from pathlib import Path
from scripts.pbs_six_frontier_study import OUT,ROOT,atomic

def find(module):
    found=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes().split(b'\0')
        except OSError:continue
        if module.encode() in cmd:found.append(int(path.parent.name))
    return found

def main():
    state=json.loads((OUT/'queue.json').read_text())
    assert state['stage'].startswith(('waiting_for_labels','label_retry')),state
    labels=find('scripts.label_six_frontier');assert len(labels)==1,labels
    prior=find('scripts.queue_six_frontier_fit');assert len(prior)==1,prior
    os.kill(prior[0],signal.SIGTERM)
    for _ in range(50):
        if not find('scripts.queue_six_frontier_fit'):break
        time.sleep(.1)
    assert not find('scripts.queue_six_frontier_fit')
    assert find('scripts.label_six_frontier')==labels,'Active label worker changed unexpectedly'
    with (OUT/'queue.log').open('ab') as f:
        p=subprocess.Popen([sys.executable,'-m','scripts.queue_six_frontier_fit'],cwd=ROOT,
            stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    atomic(OUT/'queue_restart.json',dict(old=prior,new=p.pid,label_worker_unchanged=labels))
    print((OUT/'queue_restart.json').read_text())

if __name__=='__main__':main()
