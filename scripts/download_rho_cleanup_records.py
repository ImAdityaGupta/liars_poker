"""Bounded-memory final records backup prior to approved rho artifact cleanup."""
import json
from pathlib import Path
import subprocess
import transfer_cfr69_completed_archive as transfer

if __name__=='__main__':
    transfer.OUT=transfer.ROOT/'artifacts/cfr69_rho_cleanup_20261029'
    transfer.OUT.mkdir(exist_ok=True)
    if not (transfer.OUT/'result.json').exists():
        ssh=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
             '-o','ServerAliveInterval=15','-p','19239','root@175.155.64.241']
        remote='/root/liars_poker/archive_receipts/rho_cleanup_20261029/result.json'
        print('Waiting for verified VM catch-up archive...',flush=True)
        result=subprocess.run(ssh+[f'while test ! -f {remote}; do sleep 5; done; cat {remote}'],
                              check=True,stdout=subprocess.PIPE,text=True)
        transfer.save(transfer.OUT/'result.json',json.loads(result.stdout))
    meta=json.loads((transfer.OUT/'result.json').read_text())
    transfer.save(transfer.OUT/'index.json',dict(bundles=[meta]))
    transfer.download(workers=2,reserve_gib=10,limit_gib=8)
