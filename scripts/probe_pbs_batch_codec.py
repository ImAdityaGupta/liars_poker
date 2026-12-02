"""Check the installed batched codec, retaining ordinary per-array frames."""
import time
import json
import torch
from nvidia import nvcomp
from scripts.pbs_six_common import OUT,atomic


def main():
    torch.manual_seed(431);rows=[]
    arrays=[torch.randint(0,4,(n,),device='cuda',dtype=torch.uint8) for n in (2**20,3*2**20)]
    codec=nvcomp.Codec(algorithm='ANS',cuda_stream=torch.cuda.current_stream().cuda_stream,
                       checksum_policy=nvcomp.ChecksumPolicy.COMPUTE_AND_VERIFY)
    print(nvcomp.BatchArray.cuda.__doc__,flush=True)
    print(nvcomp.BatchArray.buffer_sizes.__doc__,flush=True)
    # Constructor inspection is intentionally separate from production code.
    for kind,constructor in (
        ('torch_list',lambda:nvcomp.BatchArray(arrays)),
        ('array_list',lambda:nvcomp.BatchArray([nvcomp.as_array(a) for a in arrays])),
    ):
        try:
            batch=constructor();print('constructed',kind,flush=True)
            config=codec.compression_config([a.numel() for a in arrays])
            encoded=codec.encode(batch,compression_config=config)
            decoded=codec.decode(encoded,decompression_config=codec.decompression_config(config))
            for a,b in zip(arrays,decoded):assert torch.equal(a,torch.from_dlpack(b))
            rows.append(dict(kind=kind,passed=True))
        except Exception as exc:rows.append(dict(kind=kind,error=str(exc)))
    atomic(OUT/'batch_codec_probe.json',rows);print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
