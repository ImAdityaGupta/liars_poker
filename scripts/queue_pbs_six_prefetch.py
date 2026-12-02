"""Finite transfer-overlap and high-side batching screen."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('prefetch_parity','scripts.check_pbs_state_prefetch',[],True)]
    for second,batch,leaf_rows in ((8,1,16384),(8,2,16384),(8,3,16384),
                                  (24,4,16384),(24,8,16384),(24,12,16384),
                                  (40,16,16384),(40,32,16384),(40,40,16384),
                                  (24,8,32768),(24,8,65536)):
        jobs.append((f'prefetch_{second}_{batch}_{leaf_rows}','scripts.benchmark_pbs_stream_prefetch',
                     ['--second',str(second),'--batch',str(batch),'--leaf-rows',str(leaf_rows),'--parts','4'],False))
    rows=[]
    for name,module,args,required in jobs:
        start=time.perf_counter();event(stage='transfer_overlap_check',check=name)
        log=OUT/f'{name}_v2.log'
        with log.open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'prefetch_checks_v2.json',dict(rows=rows))
        if code and (required or 'out of memory' not in log.read_text().lower()):sys.exit(code)
    event(stage='prefetch_checks_complete')
