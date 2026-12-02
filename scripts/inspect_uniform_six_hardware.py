"""Small hardware/environment receipt without credentials."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import torch

def report():
    versions={}
    for p in ('torch','triton','numpy','zstandard','nvidia-nvcomp-cu12','nvidia-nvcomp-cu13'):
        try:versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:pass
    result=dict(packages=versions,cuda=torch.cuda.is_available())
    for name,path in [('memory_max','/sys/fs/cgroup/memory.max'),('cpu_max','/sys/fs/cgroup/cpu.max')]:
        if Path(path).exists():result[name]=Path(path).read_text().strip()
    if result['cuda']:
        torch.cuda.init();p=torch.cuda.get_device_properties(0)
        result.update(gpu=p.name,gpu_gib=p.total_memory/2**30,capability=torch.cuda.get_device_capability(),
                      cuda_version=torch.version.cuda)
        a=torch.ones(100,device='cuda');result['cuda_smoke']=float(a.sum())==100
    result['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current,power.limit',
        '--format=csv,noheader'],text=True).strip()
    try:
        from nvidia import nvcomp
        result['nvcomp']=True
    except ImportError:result['nvcomp']=False
    return result

if __name__=='__main__':print(json.dumps(report(),indent=2))
