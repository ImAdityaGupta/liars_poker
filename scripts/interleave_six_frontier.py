"""Bounded diagnostic interruption; always resume the paused label process."""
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
    env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu');results=[]
    try:
        for pid in workers:os.kill(pid,signal.SIGSTOP)
        commands=[['scripts.benchmark_six_frontier_tensor']]
        for i,cmd in enumerate(commands):
            tick=time.perf_counter()
            with (OUT/f'interleave_{i}.log').open('wb') as f:
                p=subprocess.run([sys.executable,'-m',*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
            results.append(dict(command=cmd,code=p.returncode,seconds=time.perf_counter()-tick))
            atomic(OUT/'interleave_results.json',results)
            if p.returncode:raise RuntimeError(f'Diagnostic failed: {cmd}')
    finally:
        for pid in workers:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
        atomic(OUT/'interleave_done.json',dict(resumed=workers,results=results))

if __name__=='__main__':main()
