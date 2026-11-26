"""Verify runtime-fix gates and explicitly record the source-only migration.

Preserves the old receipt, all policy/data artifacts, configuration, network
hash and seeds. Only the two reviewed runtime source hashes may change.
"""
import argparse
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_repair_20261120/runtime_fix'
FOLDER=OUT.parent/'learned_gsg_o4096_m2048_v2'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(apply=False):
    suites=ET.parse(OUT/'tests.xml').getroot().findall('.//testsuite')
    assert suites and sum(int(s.get('tests',0)) for s in suites)>=25
    assert all(int(s.get('failures',0))==0 and int(s.get('errors',0))==0 and
               int(s.get('skipped',0))==0 for s in suites)
    full=json.loads((OUT/'after_final.json').read_text())
    stress=json.loads((OUT/'native_stress_reused_stream.json').read_text())
    assert full['passed'] and stress['passed'] and len(stress['records'])>=24
    log=(OUT/'native_stress_reused_stream.log').read_text()
    assert 'exited normally' in log and 'received signal' not in log
    observed=[r['released_allocated_gib'] for r in stress['records'][4:]]
    assert max(observed)-min(observed)<.01, 'Persistent workspace growth remains'
    assert '"saved_score_parity": true' in (OUT/'after_final.log').read_text()
    receipt=FOLDER/'manifest.json'
    before=json.loads(receipt.read_text())
    current={name:sha(ROOT/'scripts'/name) for name in before['code']}
    changed={name for name,digest in current.items() if digest!=before['code'][name]}
    expected={'pbs_repair_search.py','run_pbs_repair_campaign.py'}
    assert changed==expected, f'Unexpected source changes: {changed}'
    for name in changed:
        assert sha(OUT/'before'/name)==before['code'][name], 'Original source receipt mismatch'
    assert sha(ROOT/'artifacts/pbs_pairwise_matrix_20261113/models/A011.pt')==before['model_sha256']
    after=dict(before,code=current)
    evidence=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  before_manifest_sha256=sha(receipt),changed_files=sorted(changed),
                  tests=sum(int(s.get('tests',0)) for s in suites),
                  full_position=full,native_stress=stress,
                  explanation='No policy arithmetic, data, model, recipe or seeds changed. Stop after exporting the selected pre-update policy; synchronize and release graph/workspace ownership; reuse warm-up stream.',
                  native_cause='Original SIGSEGV was not reproduced. The subsequent OOM was reproduced and fixed. Native recovery is bounded to one fresh-process retry per phase.',
                  queue_sha256=sha(ROOT/'scripts/queue_pbs_repair_overnight.py'),
                  result_hashes={p.name:sha(p) for p in sorted((FOLDER/'records').glob('*.json'))},
                  applied=apply)
    if apply:
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:command=p.read_bytes()
            except FileNotFoundError:continue
            assert not (b'/python' in command and any(name in command for name in
                        (b'run_pbs_repair_campaign.py',b'queue_pbs_repair_overnight.py',b'diagnose_pbs_repair_runtime.py'))), 'Worker/probe still active'
        archive=FOLDER/('manifest_before_runtime_fix_'+evidence['before_manifest_sha256'][:12]+'.json')
        assert not archive.exists(), 'Already migrated'
        archive.write_bytes(receipt.read_bytes())
        temp=receipt.with_suffix('.tmp');temp.write_text(json.dumps(after,indent=2));temp.replace(receipt)
        path=OUT/'release.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(evidence,indent=2));temp.replace(path)
    print(json.dumps({k:evidence[k] for k in ('utc','changed_files','tests','native_cause','applied')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true')
    main(parser.parse_args().apply)
