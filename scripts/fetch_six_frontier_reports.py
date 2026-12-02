"""Download and verify small study reports, never checkpoint tensors."""
from pathlib import Path
import json,hashlib,tarfile
import paramiko

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_frontier_20261201/reports'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect('84.216.160.221',port=40084,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),
        look_for_keys=False,allow_agent=False,timeout=25)
    _,out,err=c.exec_command('cd /root/liars_poker && /venv/main/bin/python -m scripts.pack_six_frontier_reports')
    receipt=json.loads(out.read());assert out.channel.recv_exit_status()==0,err.read()
    s=c.open_sftp();s.get('/root/liars_poker/artifacts/pbs_six_frontier_20261201/reports.tar.gz',str(OUT/'reports.tar.gz'))
    s.close();c.close()
    archive=OUT/'reports.tar.gz';assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    with tarfile.open(archive) as tar:
        for member in tar:
            assert member.isfile() and member.size<20*2**20
            target=(OUT/member.name).resolve();assert target.is_relative_to(OUT.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as f,target.open('wb') as dest:dest.write(f.read())
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

if __name__=='__main__':main()
