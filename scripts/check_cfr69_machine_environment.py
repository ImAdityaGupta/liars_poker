import json,os,platform,subprocess
import torch
torch.set_num_threads(1)
x=torch.randn((512,512),device='cuda');y=x@x;torch.cuda.synchronize()
print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
    gpu_memory=torch.cuda.get_device_properties(0).total_memory,cpu_count=os.cpu_count(),
    platform=platform.platform(),finite=bool(y.isfinite().all()),
    lscpu=subprocess.check_output(['lscpu'],text=True)),indent=2))
