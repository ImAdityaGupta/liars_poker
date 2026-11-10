"""Download approved compact backups with bounded RAM and verify every member."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import transfer_cfr69_completed_archive as transfer

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('role', choices=['forks', 'meta']); a = ap.parse_args()
    transfer.OUT = transfer.ROOT/'artifacts/showdown_compact_backup_20261103'/a.role
    transfer.OUT.mkdir(parents=True, exist_ok=True)
    host, port = ('38.65.92.36', 28800) if a.role == 'forks' else ('ssh3.vast.ai', 29368)
    known = transfer.ROOT/'artifacts/showdown_hybrid45_setup/known_hosts' if a.role == 'forks' else None
    ssh = ['ssh', '-i', str(Path.home()/'.ssh/arena_key'), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-p', str(port)]
    if known: ssh += ['-o', 'UserKnownHostsFile='+str(known)]
    ssh += ['root@'+host, 'cat /root/liars_poker/archive_receipts/showdown_compact_20261103/'+a.role+'.json']
    record = json.loads(subprocess.check_output(ssh, timeout=60))
    transfer.save(transfer.OUT/'receipt.json', record)
    transfer.save(transfer.OUT/'index.json', dict(bundles=[record]))
    transfer.download(workers=2, reserve_gib=10, limit_gib=2, ssh_host=host, ssh_port=port, known_hosts=known)
    subprocess.run([sys.executable, str(transfer.ROOT/'scripts/archive_showdown_compact_20261103.py'),
                    'verify', str(transfer.OUT/Path(record['archive']).name), '--receipt', str(transfer.OUT/'receipt.json')], check=True)
