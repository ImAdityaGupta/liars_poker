"""Inspect the installed compression API without importing any training run."""
import inspect
import torch
from nvidia import nvcomp

print('torch', torch.__version__, 'nvcomp', nvcomp.__file__)
for name in ('as_array', 'Codec'):
    item = getattr(nvcomp, name)
    print(name, getattr(item, '__doc__', ''))
for name in ('encode', 'decode', 'compression_config', 'decompression_config'):
    print(name, getattr(nvcomp.Codec, name).__doc__)
print('batch API', [(n, getattr(nvcomp,n).__doc__) for n in dir(nvcomp) if 'batch' in n.lower()])
print('BatchArray methods',[(n,getattr(nvcomp.BatchArray,n).__doc__) for n in dir(nvcomp.BatchArray) if not n.startswith('__')])
