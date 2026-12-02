"""Sequential, bounded throughput probes; production remains paused."""
import subprocess
import sys
from scripts.pbs_six_common import OUT,atomic,event


def main():
    tasks=[('storage_exact',['scripts.check_pbs_speed_storage']),
           ('child_exact',['scripts.check_pbs_child_batching','--fast'])]
    for second,batch in ((1,1),(20,5),(40,32)):
        for split,reuse in ((False,False),(False,True),(True,True),(True,False)):
            name=f'cycle_{second}_{batch}_split{int(split)}_reuse{int(reuse)}'
            cmd=['scripts.benchmark_pbs_stream_prefetch','--second',str(second),'--batch',str(batch),
                 '--parts','6','--prefetch-only']
            if split:cmd+=['--split12']
            if reuse:cmd+=['--reuse-output']
            tasks.append((name,cmd))
    for bulk,fence in ((False,False),(True,False),(True,True)):
        cmd=['scripts.profile_pbs_grown_batches','--tag','production_uniform6_10m_v1','--raw-children']
        if bulk:cmd+=['--bulk-support']
        if fence:cmd+=['--parent-fence']
        tasks.append((f'grown_bulk{int(bulk)}_parentfence{int(fence)}',cmd))
    rows=[]
    for name,cmd in tasks:
        event(stage='speed_probe_started',name=name)
        log=OUT/f'speed_{name}.log'
        with log.open('wb') as f:
            r=subprocess.run([sys.executable,'-u','-m',*cmd],stdout=f,stderr=subprocess.STDOUT)
        row=dict(name=name,exit_code=r.returncode,log=str(log));rows.append(row)
        atomic(OUT/'speed_probe_queue.json',dict(rows=rows,current=name))
        event(stage='speed_probe_finished',**row)
        if r.returncode:raise RuntimeError(f'{name} failed; inspect {log}')


if __name__=='__main__':main()
