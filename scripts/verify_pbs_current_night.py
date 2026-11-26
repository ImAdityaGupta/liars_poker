"""Read-only production verification and a small durable experiment note."""
import json,shutil,subprocess,time
from pathlib import Path
out=Path('artifacts/pbs_current_half_20261116')
queue=json.loads((out/'supervisor.json').read_text());assert queue['kind']=='learning'
worker=json.loads((out/'worker_pid.json').read_text());pid=worker['pid']
cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
assert b'run_pbs_current_half_learning.py' in cmd and b'--smoke' not in cmd
config=json.loads((out/'config.json').read_text())
assert config['episodes']==4096 and config['updates']==512 and config['max_rounds']==0
assert not (out/'PAUSE').exists() and not (out/'failed.json').exists()
for name in ('gpu_smoke','resume_gate','numerical_and_batch_gate'):
    assert json.loads((out/f'{name}_passed.json').read_text())['passed']
events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
updates=[e['update'] for e in events if e.get('kind')=='broad_search']
assert len(set(updates))>=3 and max(updates)>=64
assert (out/'checkpoint.pt').stat().st_size>1000000
gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True)
assert str(pid) in gpu
record=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=pid,
    stage=events[-1]['kind'],round=events[-1]['round'],last_opening_updates=updates[-3:],
    indefinite=True,checkpoint_bytes=(out/'checkpoint.pt').stat().st_size,
    free_gib=shutil.disk_usage(out).free/2**30,gpu_process=gpu.strip(),gates_passed=True)
(out/'launch_verified.json').write_text(json.dumps(record,indent=2))
with Path('docs/experiments/showdown_rank6/2026-11-16_04-50-00_5v5_current_half_correction_overnight.md').open('a') as f:
    f.write(f'\n### Production verification — {record["utc"]}\n\n'
        f'Worker {pid} is live on CUDA, checkpoint exists, and the real512-update opening has advanced through'
        f' {updates[-3:]}. This is the initial baseline evaluation; first collection/fitting follows in the same'
        ' tested indefinite learner process. The coordinator alone is not the verification. '
        f'{record["free_gib"]:.1f}GiB disk free. Dashboard: http://localhost:18810.\n')
print(json.dumps(record,indent=2))
