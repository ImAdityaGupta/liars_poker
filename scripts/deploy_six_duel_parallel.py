"""Replace slow provider copy with the existing VM-only scoped migration key."""
import json
from pathlib import Path
from scripts.manage_six_g0 import rental,connect,command,endpoint
from scripts.manage_six_duel import ROOT,BASE,REMOTE,OLD,NEW,save

def main():
    from vastai.api.client import VastClient
    from vastai.api.storage import cancel_copy
    key=(Path.home()/'.config/vastai/vast_api_key').read_text().strip()
    client=VastClient(api_key=key,timeout=60,retry=1)
    if not (BASE/'provider_copy_cancelled.json').exists():
        reply=cancel_copy(client,f'C.{NEW}')
        save('provider_copy_cancelled.json',dict(success=bool(reply.get('success')) if isinstance(reply,dict) else False))
    source=rental(OLD);destination=rental(NEW)
    host,port=endpoint(source)
    with connect(source) as old,connect(destination) as new:
        with old.open_sftp() as s,new.open_sftp() as d:
            public=d.open('/root/liars_poker/artifacts/pbs_uniform_six_20261129/migration_1tb_20261201/transfer_key.pub').read()
            with s.open(REMOTE+'/destination.pub','wb') as f:f.write(public)
            for conn in (s,d):conn.put(str(ROOT/'scripts/transfer_six_duel_ranges.py'),REMOTE+'/transfer_six_duel_ranges.py')
            d.put(str(BASE/'export_verified.json'),REMOTE+'/source2580/export_verified.json')
        command(old,f'/venv/main/bin/python {REMOTE}/transfer_six_duel_ranges.py authorize')
        result=json.loads(command(new,f'/venv/main/bin/python {REMOTE}/transfer_six_duel_ranges.py launch --host {host} --port {port} --workers 16'))
        save('parallel_launch.json',result);print(json.dumps(result))

if __name__=='__main__':main()
