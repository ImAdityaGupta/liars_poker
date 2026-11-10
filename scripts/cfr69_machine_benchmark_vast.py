"""Narrow Vast CLI wrapper: print selected operational fields, never credentials."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def call(*args):
    p=subprocess.run([shutil.which('vastai'),*map(str,args),'--raw'],capture_output=True,text=True,check=True)
    try:return json.loads(p.stdout)
    except json.JSONDecodeError:
        # Some CLI commands prepend a human-readable notice to their JSON.
        decoder=json.JSONDecoder()
        for i,c in enumerate(p.stdout):
            if c not in '{[':continue
            try:return decoder.raw_decode(p.stdout[i:])[0]
            except json.JSONDecodeError:pass
        categories = [term for term in ('unavailable', 'not available', 'no longer', 'credit', 'balance',
                                        'maintenance', 'invalid', '404', '400', '429', '500', '502', '503')
                      if term in (p.stdout + p.stderr).lower()]
        raise RuntimeError(f'Vast returned no JSON; inspect instance state before retrying; error categories={categories}') from None


def rows(value):
    if isinstance(value,str):return rows(json.loads(value))
    if isinstance(value,list):return value
    for name in ('offers','instances','results'):
        if name in value:return rows(value[name])
    return [value]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['search','create','status','balance','attach','stop','destroy-benchmark'])
    p.add_argument('--query');p.add_argument('--offer',type=int);p.add_argument('--label');p.add_argument('--disk',type=int,default=100)
    p.add_argument('--output',type=Path);p.add_argument('--instance',type=int)
    p.add_argument('--public-key-file',type=Path);a=p.parse_args()
    if a.action=='search':
        data=rows(call('search','offers',a.query,'--order','dph_total','--limit',12,'--storage',a.disk))
        keys=('id','gpu_name','dph_total','cpu_name','cpu_cores_effective','cpu_ram','gpu_ram','disk_space','inet_up','inet_down','inet_up_cost','inet_down_cost','reliability','cuda_max_good','duration','end_date','rental_end_date','machine_id','maintenance_start','maintenance_end')
        result=[{k:r.get(k) for k in keys} for r in data]
    elif a.action=='create':
        r=call('create','instance',a.offer,'--image','vastai/pytorch:@vastai-automatic-tag',
               '--disk',a.disk,'--ssh','--direct','--cancel-unavail','--label',a.label)
        result={k:r.get(k) for k in ('success','new_contract','error','msg')}
    elif a.action=='status':
        data=rows(call('show','instances'));keys=('id','actual_status','status_msg','label','gpu_name','dph_total','ssh_host','ssh_port','public_ipaddr','ports')
        result=[{k:r.get(k) for k in keys} for r in data]
    elif a.action=='attach':
        public=a.public_key_file.read_text().strip()
        if not public.startswith('ssh-ed25519 '):raise ValueError('Expected an ed25519 public key')
        q=subprocess.run([shutil.which('vastai'),'attach','ssh',str(a.instance),public],capture_output=True,text=True)
        if q.returncode:raise RuntimeError(f'Public-key attachment failed: exit {q.returncode}')
        result=dict(instance=a.instance,public_key_attached=True)
    elif a.action=='destroy-benchmark':
        # Explicitly authorized cleanup on 26 October. Never include the trainer.
        if a.instance not in {57851016,57850939,57856782}:
            raise ValueError('Not one of the three authorized benchmark instances')
        q=subprocess.run([shutil.which('vastai'),'destroy','instance',str(a.instance),'--yes'],capture_output=True,text=True)
        if q.returncode:raise RuntimeError(f'Destroy failed: exit {q.returncode}')
        # This CLI emits plain text even with --raw. Verify via a fresh listing.
        if any(int(r['id'])==a.instance for r in rows(call('show','instances'))):
            raise RuntimeError('Instance remains listed after destroy; verify pending state')
        result=dict(instance=a.instance,destroy_requested=True)
    elif a.action=='stop':
        q=subprocess.run([shutil.which('vastai'),'stop','instance',str(a.instance)],capture_output=True,text=True)
        if q.returncode:raise RuntimeError(f'Stop failed: exit {q.returncode}')
        result=dict(instance=a.instance,stop_requested=True)
    else:
        r=call('show','user');result={k:r.get(k) for k in ('balance','credit','balance_threshold')}
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
