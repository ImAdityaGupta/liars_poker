"""Source-side resumable VM transfer; never sends its private key."""
import argparse
import json
from pathlib import Path
import subprocess
import time

KEY = Path('/root/.ssh/showdown_migration_20261030')
OUT = Path('/root/liars_poker/archive_receipts/showdown_migration_20261030')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('action', choices=['key','transfer','proxy-test']); a=p.parse_args()
    if a.action=='key':
        if not KEY.exists():
            subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(KEY)], check=True)
        print('Public transfer key ready')
    elif a.action=='proxy-test':
        start=time.time()
        result=subprocess.run(['ssh','-i',str(KEY),'-p','29368','-o','BatchMode=yes',
            '-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=15','root@ssh3.vast.ai',
            'dd of=/dev/null bs=1048576 status=none'],input=b'\0'*(8*2**20),timeout=45)
        print(json.dumps(dict(seconds=time.time()-start,code=result.returncode)),flush=True)
    else:
        while not (OUT/'result.json').exists():
            time.sleep(2)
        ssh=f'ssh -i {KEY} -p 41237 -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6'
        target='root@179.255.115.6'
        subprocess.run(ssh.split()+[target,'mkdir -p /root/showdown_migration'],check=True)
        command=['rsync','-t','--partial','--append-verify','--timeout=120','--info=progress2','-e',ssh,
                 str(OUT/'showdown_migration.tar.zst'), str(OUT/'result.json'),target+':/root/showdown_migration/']
        for attempt in range(20):
            result=subprocess.run(command)
            if result.returncode==0:
                (OUT/'transfer_complete.json').write_text(json.dumps(dict(completed_unix=time.time(),destination=target)))
                break
            time.sleep(15)
        else:
            raise RuntimeError('Transfer failed after resumable retries')
