"""Proactive guards evaluated only between complete CFR updates."""
from pathlib import Path

GIB=2**30

def available_memory(meminfo=Path('/proc/meminfo'),cgroup=Path('/sys/fs/cgroup')):
    info={line.split(':')[0]:int(line.split()[1])*1024 for line in meminfo.read_text().splitlines()}
    available=info['MemAvailable']
    try:
        limit=(cgroup/'memory.max').read_text().strip()
        if limit!='max':
            current=int((cgroup/'memory.current').read_text())
            stat=dict(line.split() for line in (cgroup/'memory.stat').read_text().splitlines())
            # Inactive file cache is reclaimable; pinned/shared anonymous pages are not.
            available=min(available,max(0,int(limit)-current+int(stat.get('inactive_file',0))))
    except FileNotFoundError:
        try:
            root=cgroup/'memory'
            limit=int((root/'memory.limit_in_bytes').read_text())
            current=int((root/'memory.usage_in_bytes').read_text())
            stat=dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
            available=min(available,max(0,limit-current+int(stat.get('total_inactive_file',stat.get('inactive_file',0)))))
        except FileNotFoundError:
            pass
    return available

def pause_reasons(*,average_bytes,average_limit,growth_bytes,available_bytes,
                  average_margin=4*GIB,host_margin=12*GIB):
    growth=max(0,growth_bytes)
    reserve=max(average_margin,2*growth)
    reasons=[]
    if average_limit-average_bytes<=reserve:
        reasons.append('average pool approaching capacity')
    if available_bytes<=max(host_margin,2*growth+4*GIB):
        reasons.append('host memory approaching capacity')
    return reasons

class ResourceGuard:
    def __init__(self):self.previous=None
    def check(self,stream):
        average=stream.online_average
        if average is None:return None
        used=average.bytes;growth=0 if self.previous is None else used-self.previous
        self.previous=used;available=available_memory()
        limit=average.sparse.codec.pool.max_bytes
        reasons=pause_reasons(average_bytes=used,average_limit=limit,growth_bytes=growth,available_bytes=available)
        return dict(reasons=reasons,average_gib=used/GIB,average_limit_gib=limit/GIB,
                    recent_growth_gib=growth/GIB,available_host_gib=available/GIB) if reasons else None
