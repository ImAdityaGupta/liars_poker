"""Detach one bounded follow-up queue; the existing duel keeps its runtime."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

def main(a):
    pids=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:words=path.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.queue_six_gadgets' in words and (not a.append or all(p.encode() in words for p in a.panels)):
            pids.append(int(path.parent.name))
    if not pids and (a.append or not (OUT/'complete.json').exists()):
        args=[sys.executable,'-u','-m','scripts.queue_six_gadgets','--source',a.source,'--tag',a.tag,'--panels',*a.panels]
        if a.wait_dir:args+=['--wait-dir',a.wait_dir]
        if a.append:args+=['--wait-lock']
        else:atomic(OUT/'queue.json',dict(stage='queued',tag=a.tag,panels=a.panels))
        with (OUT/'launcher.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(args,cwd=ROOT,env=os.environ,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        pids=[child.pid]
    result=dict(pids=pids,source=a.source,tag=a.tag,panels=a.panels)
    atomic(OUT/('append_'+'_'.join(a.panels)+'.json' if a.append else 'launch.json'),result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--panels',nargs='+',required=True);p.add_argument('--wait-dir');p.add_argument('--append',action='store_true');main(p.parse_args())
