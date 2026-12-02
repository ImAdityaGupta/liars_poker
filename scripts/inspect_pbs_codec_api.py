"""Read installed compression API documentation; no GPU workload."""
from nvidia import nvcomp
for name in ('encode','decode','get_max_comp_buffer_size','compression_config'):
    print(name, getattr(nvcomp.Codec,name).__doc__)
print('Array',getattr(nvcomp,'Array',None))
print('BatchArray',nvcomp.BatchArray.__doc__)
print('BatchArray init',nvcomp.BatchArray.__init__.__doc__)
print('BatchArray members',dir(nvcomp.BatchArray))
print('BatchArray.cuda',nvcomp.BatchArray.cuda.__doc__)
print('BatchArray.cpu',nvcomp.BatchArray.cpu.__doc__)
print('BatchArray.buffer_sizes',nvcomp.BatchArray.buffer_sizes.__doc__)
print('as_array',nvcomp.as_array.__doc__)
for name in dir(nvcomp):
    if 'batch' in name.lower() and name!='BatchArray':print(name,getattr(nvcomp,name).__doc__)
