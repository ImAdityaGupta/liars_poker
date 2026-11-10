"""Wait for the four-game archive, then download with two bounded-memory streams."""
import json
from pathlib import Path
import subprocess
import time
import transfer_cfr69_completed_archive as transfer

if __name__=='__main__':
    transfer.OUT=transfer.ROOT/'artifacts/showdown_parked_backup_20261030'
    transfer.OUT.mkdir(parents=True,exist_ok=True)
    ssh=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
         '-o','ConnectTimeout=20','-p','29368','root@ssh3.vast.ai']
    remote='/root/liars_poker/archive_receipts/showdown_parked_20261030/result.json'
    transfer.save(transfer.OUT/'transfer_progress.json',dict(status='waiting_for_archive',updated=time.time()))
    while True:
        reply=subprocess.run(ssh+['cat '+remote],capture_output=True,text=True,timeout=45)
        if reply.returncode==0:
            meta=json.loads(reply.stdout);break
        time.sleep(10)
    transfer.save(transfer.OUT/'index.json',dict(bundles=[meta]))
    transfer.download(workers=2,reserve_gib=8,limit_gib=5.5,ssh_host='ssh3.vast.ai',ssh_port=29368)
