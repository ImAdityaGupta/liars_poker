"""Narrow storage operations. Never deletes artifacts or destroys rentals."""
import argparse,json,time
from pathlib import Path
from scripts.manage_six_g0 import cli,rental,connect,command
from vastai.api.client import VastClient
from vastai.api.storage import copy
BASE=Path('artifacts/six_retirement_plan_20261201/storage_20261202')
def save(name,obj):
    BASE.mkdir(parents=True,exist_ok=True)
    (BASE/name).write_text(json.dumps(obj,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['status','copy','remote','stage'])
    p.add_argument('--instance',type=int,default=63415361);p.add_argument('--command')
    p.add_argument('--source');p.add_argument('--destination');p.add_argument('--receipt',default='copy.json');a=p.parse_args()
    if a.action=='status':
        rows=json.loads(cli('show','instances','--raw'))
        for r in rows:
            if r['id'] in (61054688,63261329,63415361,63649537):
                print(json.dumps({k:r.get(k) for k in ('id','actual_status','intended_status','status_msg','disk_usage','dph_total')}))
        vols=json.loads(cli('show','volumes','--raw'));save('volumes.json',vols)
        print(json.dumps({'volumes':vols}))
    elif a.action=='copy':
        from vastai.utils import parse_vast_url
        src,sp=parse_vast_url(a.source);dst,dp=parse_vast_url(a.destination)
        client=VastClient(api_key=(Path.home()/'.config/vastai/vast_api_key').read_text().strip(),timeout=60,retry=1)
        result=copy(client,src,dst,sp,dp)
        while isinstance(result,str):
            try:result=json.loads(result)
            except json.JSONDecodeError:raise RuntimeError('Unexpected transfer response; source retained')
        assert isinstance(result,dict) and result.get('success'), 'Transfer request rejected; source retained'
        receipt=dict(source=a.source,destination=a.destination,success=True,response_keys=list(result),utc=time.time())
        save(a.receipt,receipt);print(json.dumps(receipt))
    elif a.action=='stage':
        with connect(rental(a.instance)) as c:
            print(command(c,'ps -eo pid,args | grep -E "queue_six|exact_six|stage_s6"'))
            dest='/root/liars_poker/artifacts/s6_storage_20261202'
            with c.open_sftp() as s:s.put('scripts/stage_s6_archive_20261202.py',dest+'/stage.py')
            print(command(c,'nohup /venv/main/bin/python -u '+dest+'/stage.py > '+dest+'/stage.log 2>&1 < /dev/null & echo $!'))
    else:
        with connect(rental(a.instance)) as c:print(command(c,a.command,timeout=120))
if __name__=='__main__':main()
