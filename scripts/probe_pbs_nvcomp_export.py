"""Check zero-copy compressed-buffer export and synchronization cost."""
import argparse
import json
import time
import torch
from nvidia import nvcomp
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    print(nvcomp.Array.__dlpack__.__doc__,flush=True)
    codec=nvcomp.Codec(algorithm='ANS',cuda_stream=torch.cuda.current_stream().cuda_stream,
                      checksum_policy=nvcomp.ChecksumPolicy.COMPUTE_AND_VERIFY)
    rows=[]
    for size in (65536,1048576,16777216):
        source=torch.randint(0,4096,(size,),dtype=torch.int16,device='cuda');config=codec.compression_config(size*2)
        for mode in ('ordinary','capsule_no_sync','array_interface'):
            elapsed=0;count=0
            try:
                for i in range(24):
                    packed=codec.encode(nvcomp.as_array(source),compression_config=config);length=int(packed.buffer_size)
                    start=time.perf_counter()
                    if mode=='ordinary':value=torch.from_dlpack(packed)
                    elif mode=='capsule_no_sync':value=torch.from_dlpack(packed.__dlpack__(stream=-1))
                    else:value=torch.as_tensor(packed,device='cuda')
                    torch.cuda.synchronize();seconds=time.perf_counter()-start
                    if i>=4:elapsed+=seconds;count+=1
                    decoded=codec.decode(nvcomp.as_array(value))
                    check=torch.from_dlpack(decoded).view(torch.int16)
                    torch.testing.assert_close(check,source,atol=0,rtol=0)
                row=dict(elements=size,mode=mode,seconds=elapsed/count,passed=True,bytes=length)
            except Exception as error:row=dict(elements=size,mode=mode,passed=False,error=str(error))
            rows.append(row);atomic(OUT/'nvcomp_export.json',dict(rows=rows));event(stage='nvcomp_export',**row)


if __name__=='__main__':main()
