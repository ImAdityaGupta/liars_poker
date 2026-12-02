"""Growth metadata is stored once, checksummed, and portable with a policy."""
from pathlib import Path
import json
import shutil
import tempfile
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_six_common import OUT,atomic,event


def main():
    folder=Path(tempfile.mkdtemp(prefix='growth_manifest_',dir=OUT))
    w=UpperTrace(folder,dict(test='growth_storage'),create=True)
    items=[dict(plan=i%100,batch=i%32,leaf=i,last=60,history=str((1<<68)+i)) for i in range(10000)]
    w.commit_growth(0,items)
    disk=json.loads(w.manifest_path.read_text())
    assert 'expansions' not in disk['growth'][0] and w.manifest_path.stat().st_size<4096
    restored=UpperTrace(folder,w.identity)
    assert restored.manifest['growth'][0]['expansions']==items
    restored.manifest['growth_complete']=True;restored.flush()
    assert UpperTrace(folder,w.identity).manifest['growth_complete']
    path=folder/disk['growth'][0]['file']
    result=dict(passed=True,items=len(items),manifest_bytes=w.manifest_path.stat().st_size,compressed_bytes=path.stat().st_size)
    atomic(OUT/'growth_manifest_parity.json',result);event(stage='growth_manifest_passed',**result)
    shutil.rmtree(folder)


if __name__=='__main__':main()
