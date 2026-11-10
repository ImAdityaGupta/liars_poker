"""Finish explicitly approved cleanup only after local catch-up verification."""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/cfr69_rho_cleanup_20261029'
receipt=OUT/'catchup.tar.zst.verified.json'
print('Waiting for laptop catch-up SHA-256 verification before remote deletion.',flush=True)
while not receipt.exists():time.sleep(5)
meta=json.loads((OUT/'result.json').read_text());verified=json.loads(receipt.read_text())
assert verified['bytes']==meta['bytes'] and verified['sha256']==meta['sha256']
assert (OUT/'catchup.tar.zst').stat().st_size==meta['bytes']
for folder,name in (
    ('cfr69_rho_archive_20261029','rho_policies_evidence.tar.zst'),
    ('cfr69_completed_archive_20261027','policies.tar.zst'),
    ('cfr69_completed_archive_20261027','records_code_research.tar.zst'),
    ('cfr69_completed_archive_20261027','hybrid_resume.tar.zst'),
    ('cfr69_mu_archive_20261027','mu_snapshots_logs_resume.tar.zst')):
    p=ROOT/'artifacts'/folder/name
    record=json.loads(p.with_name(name+'.verified.json').read_text())
    assert p.stat().st_size==record['bytes'],p
key=str(Path.home()/'.ssh/arena_key')
host='root@175.155.64.241'
remote='/root/liars_poker/archive_receipts/rho_cleanup_20261029'
scp=['scp','-i',key,'-o','BatchMode=yes','-P','19239']
ssh=['ssh','-i',key,'-o','BatchMode=yes','-o','ServerAliveInterval=15','-p','19239',host]
subprocess.run(scp+[str(receipt),host+':'+remote+'/laptop_verified.json'],check=True)
print('Laptop archives verified; clearing the captured historical artifact set.',flush=True)
with (OUT/'cleanup_ssh.log').open('w') as log:
    result=subprocess.run(ssh+['cd /root/liars_poker && /venv/main/bin/python -u scripts/retire_rho_artifacts_20261029.py cleanup'],
                          stdout=log,stderr=subprocess.STDOUT)
assert result.returncode==0,'Remote cleanup did not report success; inspect cleanup_ssh.log'
subprocess.run(scp+[host+':'+remote+'/cleanup_result.json',str(OUT/'cleanup_result.json')],check=True)
result=json.loads((OUT/'cleanup_result.json').read_text())
assert result['artifacts_empty']
print(json.dumps(dict(status='complete',freed_gib=(result['after_disk']['free']-result['before_disk']['free'])/2**30,
                      free_gib=result['after_disk']['free']/2**30)),flush=True)
