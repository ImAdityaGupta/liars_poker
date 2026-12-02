"""User-authorized replacement of benchmark 63232151 with 400 GB on its host."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from scripts.cfr69_machine_benchmark_vast import call,rows


def main():
    root=Path('artifacts/pbs_uniform_six_20261129')
    checks={
        root/'hardware_results/63232151/results.tar.gz':'b9d53d770d1963c0b31ecd9d6eda24191f727486fb057374cff33dc958c76013',
        root/'hardware_results/63232151/kernel_port/5090-kernel-results.tar.gz':'043681d4d649478da12ec77ae2452a3ecbee87fe8cfc8c64f2658f389cbf2455'}
    for path,wanted in checks.items():
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==wanted
    assert (root/'pipeline_results/hardware_benchmark_input.tar.gz').stat().st_size==39600425
    old=next(r for r in rows(call('show','instances')) if int(r['id'])==63232151)
    assert old['machine_id']==101691 and old['gpu_name']=='RTX 5090'
    out=root/'hardware_results/checkpoint_rental_replacement.json'
    receipt=dict(old_instance=63232151,machine=101691,disk_gb=400,backups_verified=True)
    def save():out.write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
    p=subprocess.run([shutil.which('vastai'),'destroy','instance','63232151','--yes'],capture_output=True,text=True)
    if p.returncode:raise RuntimeError(f'Approved destroy failed: exit {p.returncode}')
    assert not any(int(r['id'])==63232151 for r in rows(call('show','instances')))
    receipt['old_destroyed']=True;save()
    offers=rows(call('search','offers','machine_id=101691 num_gpus=1 gpu_name=RTX_5090 rentable=true rented=false',
                    '--storage',400,'--limit',10))
    offers=[r for r in offers if r.get('id') and r.get('disk_space',0)>=400 and r.get('dph_total',99)<=1.17]
    if not offers:raise RuntimeError('Same-host offer unavailable; no substitute rented')
    offer=min(offers,key=lambda r:r['dph_total'])
    receipt.update(offer=offer['id'],dph_total=offer['dph_total']);save()
    result=call('create','instance',offer['id'],'--image','vastai/pytorch:@vastai-automatic-tag',
                '--disk',400,'--ssh','--direct','--cancel-unavail','--label','uniform6-checkpoint-5090-400GB')
    receipt['created']={k:result.get(k) for k in ('success','new_contract','error','msg')};save()


if __name__=='__main__':main()
