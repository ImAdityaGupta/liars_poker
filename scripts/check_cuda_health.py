"""Read-only CUDA allocation/matmul/synchronisation probe; no CPU fallback."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time


def main(a):
    import torch
    started=time.perf_counter()
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                cuda_available=torch.cuda.is_available(),torch_version=torch.__version__)
    try:
        result['gpu']=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,power.draw',
                                     '--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
        x=torch.ones((1024,1024),device='cuda');y=x@x
        torch.cuda.synchronize()
        assert float(y[0,0])==1024
        result['probe_passed']=True
    except Exception as e:
        result.update(probe_passed=False,error=type(e).__name__+': '+str(e))
    result['seconds']=time.perf_counter()-started
    result['kind']='healthy' if result['probe_passed'] else 'blocked_cuda'
    if a.out:Path(a.out).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return 0 if result['probe_passed'] else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out');raise SystemExit(main(p.parse_args()))
