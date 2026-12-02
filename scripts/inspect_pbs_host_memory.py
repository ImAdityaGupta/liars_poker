"""Inspect supported allocator controls without allocating GPU state."""
import json
import torch

print(json.dumps({name:[x for x in dir(obj) if 'host' in x.lower() and any(w in x.lower() for w in ('cache','memory','alloc'))]
                  for name,obj in [('cuda',torch.cuda),('memory',torch.cuda.memory),('C',torch._C)]}))
