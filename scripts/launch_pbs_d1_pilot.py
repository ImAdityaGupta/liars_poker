"""Start only the finite controlled pilot after verifying the GPU is idle."""
import fcntl,json,os,subprocess,sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
out=Path('artifacts/pbs_block_d1_pilot_20261116');out.mkdir(parents=True,exist_ok=True)
with Path('artifacts/pbs_dual_gpu.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
with (out/'runner.log').open('a') as f:
    p=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_block_d1_pilot.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(out/'launch.json').write_text(json.dumps(dict(pid=p.pid)));print(json.dumps(dict(pid=p.pid)))
