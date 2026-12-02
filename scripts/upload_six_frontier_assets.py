"""Bounded, parallel upload of the explicitly selected frozen opponent assets."""
from pathlib import Path
import concurrent.futures as cf,json,time,hashlib,os
import paramiko
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('PBS_SIX_FRONTIER_OUT',ROOT/'artifacts/pbs_six_frontier_20261201'))
HOST=os.environ.get('PBS_SIX_UPLOAD_HOST','84.216.160.221')
PORT=int(os.environ.get('PBS_SIX_UPLOAD_PORT','40084'))
def connect():
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST,port=PORT,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),look_for_keys=False,allow_agent=False,timeout=25)
    return c
def piece(task):
    row,start,n=task;c=connect();s=c.open_sftp();path='/root/liars_poker/'+row['remote']+'.upload'
    with open(row['local'],'rb') as f,s.open(path,'r+') as out:
        f.seek(start);out.seek(start);out.set_pipelined(True);remaining=n
        while remaining:
            b=f.read(min(1024*1024,remaining));out.write(b);remaining-=len(b)
    s.close();c.close();return n
def main():
    rows=json.loads((OUT/'asset_manifest.json').read_text());c=connect();s=c.open_sftp();tasks=[]
    for row in rows:
        path='/root/liars_poker/'+row['remote'];parent=str(Path(path).parent).replace('\\','/')
        _,out,err=c.exec_command('mkdir -p '+parent);assert out.channel.recv_exit_status()==0,err.read()
        try:
            if s.stat(path).st_size==row['bytes']:continue
        except OSError:pass
        with s.open(path+'.upload','wb') as f:f.truncate(row['bytes'])
        for start in range(0,row['bytes'],128*2**20):tasks.append((row,start,min(128*2**20,row['bytes']-start)))
    s.close();c.close();done=0;start=time.time()
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for fut in cf.as_completed([pool.submit(piece,t) for t in tasks]):
            done+=fut.result();status=dict(bytes=done,total=sum(t[2] for t in tasks),seconds=time.time()-start)
            (OUT/'upload_status.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    c=connect();s=c.open_sftp()
    for row in rows:
        final='/root/liars_poker/'+row['remote'];p=final+'.upload'
        try:s.stat(p)
        except OSError:p=final
        _,out,err=c.exec_command('sha256sum '+p);checksum=out.read().decode().split()[0]
        assert out.channel.recv_exit_status()==0 and checksum==row['sha256'],row['remote']
        if p!=final:s.rename(p,final)
    s.close();c.close();(OUT/'upload_verified.json').write_text(json.dumps(dict(files=len(rows),seconds=time.time()-start)))
if __name__=='__main__':main()
