"""Launch the finite D1 benchmarks only after the fixed match has completed."""
import json,os,subprocess,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
out=Path('artifacts/pbs_block_d1_20261116');out.mkdir(parents=True,exist_ok=True)
assert json.loads(Path('artifacts/pbs_half_four_20261116/results.json').read_text())['complete']
import fcntl
with Path('artifacts/pbs_dual_gpu.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:args=(p/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError):continue
    assert not any(a.endswith(b'/benchmark_pbs_block_d1.py') for a in args),'Benchmark already running'
subprocess.run([sys.executable,'scripts/restart_pbs_half_four_dashboard.py'],check=True)
with (out/'runner.log').open('a') as f:
    p=subprocess.Popen([sys.executable,'-u','scripts/benchmark_pbs_block_d1.py',*sys.argv[1:]],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(out/'launch.json').write_text(json.dumps(dict(pid=p.pid)))
print(json.dumps(dict(pid=p.pid)))
