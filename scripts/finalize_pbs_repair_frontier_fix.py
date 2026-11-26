"""Validate and record the second runtime-only source migration, then stop."""
import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_repair_20261120/frontier_fix'
FOLDER=OUT.parent/'learned_gsg_o4096_m2048_v2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main(apply):
    suites=ET.parse(OUT/'tests.xml').getroot().findall('.//testsuite')
    tests=sum(int(s.get('tests',0)) for s in suites)
    assert tests>=27 and all(int(s.get(k,0))==0 for s in suites for k in ('failures','errors','skipped'))
    replay=json.loads((OUT/'replay_final.json').read_text())
    assert replay['passed'] and replay['records'][0]['case']=='H152_p2_0013'
    inventory=json.loads((OUT/'inventory.json').read_text())
    assert inventory[0]['case']=='H152_p2_0013'
    path=FOLDER/'manifest.json';before=json.loads(path.read_text())
    current={n:sha(ROOT/'scripts'/n) for n in before['code']}
    changed={n for n,h in current.items() if h!=before['code'][n]}
    assert changed=={'pbs_repair_search.py'},changed
    assert sha(OUT/'before/pbs_repair_search.py')==before['code']['pbs_repair_search.py']
    assert json.loads((OUT/'before/manifest.json').read_text())==before
    assert sha(ROOT/'artifacts/pbs_pairwise_matrix_20261113/models/A011.pt')==before['model_sha256']
    evidence=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),tests=tests,
                  changed_files=sorted(changed),replay=replay,inventory_positions=len(inventory),
                  before_manifest_sha256=sha(path),
                  explanation='Release finished CUDA graph pools before eager frontier ranking and final policy export. Offload unused average/history arrays during frontier ranking at all roots. Restore exact state. No changes to policy budgets, neural values, random draws, hand support or tree selection.',
                  saved_records={p.name:sha(p) for p in (FOLDER/'records').glob('*.json')},applied=apply)
    if apply:
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:argv=p.read_bytes().split(b'\0')
            except OSError:continue
            assert not any(v.split(b'/')[-1] in (b'run_pbs_repair_campaign.py',b'queue_pbs_repair_overnight.py',b'diagnose_pbs_repair_runtime.py') for v in argv),'Study worker still active'
        archive=FOLDER/('manifest_before_frontier_fix_'+sha(path)[:12]+'.json')
        assert not archive.exists()
        archive.write_bytes(path.read_bytes())
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(dict(before,code=current),indent=2));temp.replace(path)
        (OUT/'release.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps({k:evidence[k] for k in ('utc','tests','changed_files','inventory_positions','applied')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
