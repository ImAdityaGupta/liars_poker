"""Save small checkpoint-test evidence; exclude the >100 GiB solver images."""
import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import OUT,sha


def main():
    tags=('checkpoint_cycle_small_v1','checkpoint_cycle_full_v2','checkpoint_cycle_small_v2')
    for tag in tags:
        result=json.loads((OUT/tag/'cycle_passed.json').read_text())
        assert result['passed']
    assert json.loads((OUT/'direct_checkpoint_gate.json').read_text())['passed']
    files=[]
    for tag in tags:
        files += [(p,'results/'+tag+'/'+p.name) for p in (OUT/tag).iterdir()
                  if p.is_file() and p.suffix in ('.json','.log') and p.stat().st_size<64*2**20]
    files += [(OUT/'direct_checkpoint_gate.json','results/direct_checkpoint_gate.json')]
    files += [(p,'results/checkpoint_cycle_full_v1/'+p.name) for p in (OUT/'checkpoint_cycle_full_v1').glob('*.log')]
    for name in ('checkpoint_cycle_full.log','checkpoint_remaining_checks.log','checkpoint_cycle_patch.tar.gz','checkpoint_cycle_patch_v2.tar.gz'):
        p=Path('/root')/name
        if p.exists():files.append((p,'logs/'+name))
    output=Path('/root/checkpoint-cycle-results.tar.gz');members=[]
    with tarfile.open(output,'w:gz',compresslevel=3) as tar:
        for path,name in files:
            tar.add(path,arcname=name,recursive=False)
            members.append(dict(path=name,bytes=path.stat().st_size,sha256=sha(path)))
    result=dict(bytes=output.stat().st_size,sha256=sha(output),files=members)
    Path('/root/checkpoint-cycle-manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)


if __name__=='__main__':main()
