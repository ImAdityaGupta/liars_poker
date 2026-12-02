"""Read-only metadata inventory for 5v5 closeout, with no tensor loads or copies.

Stores file names/sizes and small rental metadata locally. Never starts/stops a
rental, hashes giant remote files, or changes an experiment.
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import time
from scripts.manage_six_g0 import cli, connect, command

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/six_retirement_plan_20261201'
INSTANCES = (61054688, 63261329, 63415361)
REMOTE_INVENTORY = r'''
import gzip,json,os,stat,sys
root='/root/liars_poker'
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',compresslevel=1) as out:
    for folder,dirs,files in os.walk(root+'/artifacts',followlinks=False):
        dirs[:]=[d for d in dirs if d not in ('__pycache__','.git','.venv')]
        for name in files:
            path=os.path.join(folder,name)
            try:
                s=os.lstat(path)
                if not stat.S_ISREG(s.st_mode):continue
                row=dict(path=os.path.relpath(path,root),bytes=s.st_size,
                         mtime=s.st_mtime,inode=s.st_ino,device=s.st_dev,links=s.st_nlink)
                out.write((json.dumps(row,separators=(',',':'))+'\n').encode())
            except FileNotFoundError:pass
'''


def inspect(row):
    instance = row['id']
    folder = OUT / str(instance)
    folder.mkdir(parents=True, exist_ok=True)
    keys = ('id','actual_status','end_date','machine_id','disk_space','disk_usage',
            'storage_cost','storage_total_cost','inet_up_cost','inet_down_cost',
            'internet_up_cost_per_tb','internet_down_cost_per_tb','dph_total')
    result = {key:row.get(key) for key in keys}
    if row['actual_status'] != 'running':
        result['inventory'] = 'stopped; no restart requested'
    else:
        with connect(row) as c:
            (folder/'processes.txt').write_text(command(c,'ps -eo pid,args'))
            result['gpu'] = command(c,'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader').strip()
            result['free_space'] = command(c,'df -h /root/liars_poker').strip()
            stdin,stdout,stderr = c.exec_command('/venv/main/bin/python -',timeout=120)
            stdin.write(REMOTE_INVENTORY);stdin.flush();stdin.channel.shutdown_write()
            path=folder/'files.jsonl.gz'
            with path.open('wb') as f:
                while data:=stdout.read(1024*1024):f.write(data)
            error=stderr.read().decode()
            if stdout.channel.recv_exit_status():raise RuntimeError(error)
        groups={};unique=set()
        with gzip.open(path,'rt') as f:
            for line in f:
                item=json.loads(line);group=item['path'].split('/')[1]
                dest=groups.setdefault(group,dict(files=0,logical_bytes=0,unique_bytes=0))
                dest['files']+=1;dest['logical_bytes']+=item['bytes']
                key=(item['device'],item['inode'])
                if key not in unique:dest['unique_bytes']+=item['bytes'];unique.add(key)
        result['groups']=dict(sorted(groups.items(),key=lambda kv:-kv[1]['unique_bytes']))
        result['inventory']='complete metadata only'
    (folder/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(instance=instance,status=result['inventory'],groups=result.get('groups',{}))),flush=True)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[r for r in json.loads(cli('show','instances','--raw')) if r['id'] in INSTANCES]
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(inspect,rows))
    (OUT/'summary.json').write_text(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),instances=results),indent=2))


if __name__=='__main__':main()
