from scripts.pbs_resource_guard import GIB, pause_reasons, available_memory

def test_guard_keeps_current_work_running():
    assert not pause_reasons(average_bytes=45*GIB,average_limit=70*GIB,growth_bytes=GIB,available_bytes=35*GIB)

def test_guard_stops_before_pool_or_host_limit():
    assert pause_reasons(average_bytes=67*GIB,average_limit=70*GIB,growth_bytes=0,available_bytes=35*GIB)==['average pool approaching capacity']
    assert pause_reasons(average_bytes=45*GIB,average_limit=70*GIB,growth_bytes=0,available_bytes=10*GIB)==['host memory approaching capacity']

def test_growth_jump_increases_reserve():
    assert pause_reasons(average_bytes=59*GIB,average_limit=70*GIB,growth_bytes=6*GIB,available_bytes=35*GIB)

def test_cgroup_reclaimable_file_cache_only(tmp_path):
    mem=tmp_path/'meminfo';mem.write_text('MemAvailable: 52428800 kB\n')
    (tmp_path/'memory.max').write_text(str(240*GIB))
    (tmp_path/'memory.current').write_text(str(220*GIB))
    (tmp_path/'memory.stat').write_text(f'inactive_file {5*GIB}\nshmem {190*GIB}\n')
    assert available_memory(mem,tmp_path)==25*GIB

def test_cgroup_v1_limit(tmp_path):
    mem=tmp_path/'meminfo';mem.write_text('MemAvailable: 52428800 kB\n')
    root=tmp_path/'memory';root.mkdir()
    (root/'memory.limit_in_bytes').write_text(str(240*GIB))
    (root/'memory.usage_in_bytes').write_text(str(230*GIB))
    (root/'memory.stat').write_text(f'total_inactive_file {3*GIB}\n')
    assert available_memory(mem,tmp_path)==13*GIB
