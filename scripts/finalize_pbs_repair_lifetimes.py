"""Record a tested runtime-only migration without discarding saved policies."""
import argparse,hashlib,json,time
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_repair_20261120/lifetime_fix'
FOLDER=OUT.parent/'learned_gsg_o4096_m2048_v2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main(apply):
    suites=ET.parse(OUT/'tests.xml').getroot().findall('.//testsuite')
    tests=sum(int(s.get('tests',0)) for s in suites)
    assert tests>=39 and all(int(s.get(k,0))==0 for s in suites for k in ('failures','errors','skipped'))
    check=json.loads((OUT/'validation.json').read_text())
    assert check['passed'] and len(check['bit_exact_parity'])==4
    assert check['edges']==2048470 and check['hands']==[246,246] and check['chunk']==16384
    assert check['updates']>=16 and len(check['callbacks'])==2
    assert check['after_export']['peak_allocated_gib']<22
    assert check['after_release']['allocated_gib']<2.5,'Engine tensors leaked after export'
    manifest=FOLDER/'manifest.json';before=json.loads(manifest.read_text())
    current={n:sha(ROOT/'scripts'/n) for n in before['code']}
    changed={n for n,v in current.items() if v!=before['code'][n]}
    assert changed=={'pbs_repair_search.py','run_pbs_repair_campaign.py'},changed
    assert json.loads((OUT/'before/manifest.json').read_text())==before
    for n in changed:assert sha(OUT/'before'/n)==before['code'][n]
    assert sha(ROOT/'artifacts/pbs_pairwise_matrix_20261113/models/A011.pt')==before['model_sha256']
    scores={p.name:sha(p) for p in (FOLDER/'records').glob('*.json')}
    assert len(scores)==64,'Expected all first-stage saved scores intact'
    evidence=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),tests=tests,
        changed_files=sorted(changed),validation=check,before_manifest_sha256=sha(manifest),
        saved_records=scores,applied=apply,
        explanation='Release unused reaches before averaged leaf inference; gather frontier inputs per unchanged neural chunk; bound backup gather/products by complete decision nodes; release regret temporaries at last use and attacker workspaces after each opening callback. Precision, reductions within each node, sampled iterations, leaves, growth choices and update budgets are preserved.')
    if apply:
        names=(b'run_pbs_repair_campaign.py',b'queue_pbs_repair_overnight.py',b'validate_pbs_repair_lifetimes.py')
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:argv=p.read_bytes().split(b'\0')
            except OSError:continue
            assert not any(v.split(b'/')[-1] in names for v in argv),'Study worker still active'
        archive=FOLDER/('manifest_before_lifetime_fix_'+sha(manifest)[:12]+'.json')
        assert not archive.exists();archive.write_bytes(manifest.read_bytes())
        temp=manifest.with_suffix('.tmp');temp.write_text(json.dumps(dict(before,code=current),indent=2));temp.replace(manifest)
        (OUT/'release.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps({k:evidence[k] for k in ('utc','tests','changed_files','applied')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
