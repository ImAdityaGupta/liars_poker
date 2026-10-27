"""Delete only the 18 intermediate M/Q checkpoints authorized on 27 October."""
import json
import os
import shutil
import time
from pathlib import Path

ROOT=Path('/root/liars_poker')
ART=ROOT/'artifacts'
M=ART/'cfr69_nested_meta_20261021'
Q=ART/'cfr69_p2_nested_meta_20261023'
RHO=ART/'cfr69_rho_meta_20261026'

def main():
    assert Path.cwd().resolve()==ROOT
    state=json.loads((RHO/'status.json').read_text())
    cmd=Path(f'/proc/{state["pid"]}/cmdline').read_bytes()
    assert b'run_cfr69_rho_meta.py' in cmd, 'Expected existing rho runner'
    targets=[M/x/'checkpoint.pt' for x in ['solve']+[f'solve_m{i:02d}' for i in range(2,10)]]
    targets += [Q/x/'checkpoint.pt' for x in [f'solve_q{i:02d}' for i in range(1,9)]+['smoke_solve']]
    protected=[M/'solve_m10/checkpoint.pt',Q/'solve_q09/checkpoint.pt',
               M/'solve_m02/snapshot_01000/response.npy',M/'solve_m10/snapshot_06000/response.npy']
    before={str(p):p.stat().st_size for p in protected}
    assert len(targets)==18 and len(set(targets))==18
    records=[]
    for p in targets:
        assert p.name=='checkpoint.pt' and p.resolve()==p and p.is_relative_to(ART)
        assert p.is_file() and not p.is_symlink() and p not in protected
        s=p.stat();records.append(dict(path=str(p),bytes=s.st_size,allocated_bytes=s.st_blocks*512))
    report=dict(authorized_scope='M01-M09 and Q01-Q08 plus Q smoke checkpoint.pt only',
                started=time.time(),free_before=shutil.disk_usage(ART).free,
                runner_before=state,files=records,protected=before,deleted=[])
    manifest=RHO/'approved_mq_checkpoint_cleanup_20261027.json'
    assert not manifest.exists(), 'Cleanup already recorded; inspect before retrying'
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    for p in targets:
        p.unlink();report['deleted'].append(str(p))
        manifest.write_text(json.dumps(report,indent=2)+'\n')
    os.sync()
    assert all(p.stat().st_size==before[str(p)] for p in protected)
    report.update(completed=time.time(),free_after=shutil.disk_usage(ART).free,
                  freed_allocated_bytes=sum(x['allocated_bytes'] for x in records),
                  protected_verified=True)
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','deleted','protected','runner_before')}))

if __name__=='__main__':main()
