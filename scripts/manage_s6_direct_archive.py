"""Deploy and inspect the direct archive transfer. Never destroys a rental."""
import argparse,json,time
from scripts.manage_six_g0 import ROOT,rental,connect,command,endpoint
from scripts.manage_old_research_transfer import BASE
HELPER=63649537
VOLUME=63649536
REMOTE='/root/liars_poker/artifacts/s6_storage_20261202'

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['deploy','status','get','prepare-check']);a=p.parse_args()
    if a.action=='deploy':
        assert not (BASE/'direct_archive_launched.json').exists(),'Already launched; inspect status'
        src=rental(63415361);dst=rental(HELPER)
        print(json.dumps({'helper_status':dst['actual_status'],'message':dst.get('status_msg')}),flush=True)
        with connect(dst) as c,c.open_sftp() as s:
            print(command(c,'findmnt /archive; df -h /archive; pgrep -af transfer_s6_archive_direct || true'))
            command(c,'mkdir -p /root/archive_transfer; test -x /venv/main/bin/python')
            s.put(str(ROOT/'scripts/transfer_s6_archive_direct.py'),'/root/archive_transfer/transfer.py')
            s.put(str(BASE/'MANIFEST.json'),'/root/archive_transfer/MANIFEST.json')
            public=command(c,'/venv/main/bin/python /root/archive_transfer/transfer.py key').strip()
            assert public.startswith('ssh-ed25519 ')
        with connect(src) as c,c.open_sftp() as s:
            print(command(c,'pgrep -af run_pbs_uniform_six || true'))
            s.put(str(ROOT/'scripts/transfer_s6_archive_direct.py'),REMOTE+'/transfer_s6_archive_direct.py')
            with s.open(REMOTE+'/archive_helper.pub','w') as f:f.write(public+'\n')
            print(command(c,'/venv/main/bin/python '+REMOTE+'/transfer_s6_archive_direct.py authorize'))
        host,port=endpoint(src)
        with connect(dst) as c:
            result=command(c,f'/venv/main/bin/python /root/archive_transfer/transfer.py launch --host {host} --port {port} --workers 8')
        receipt={'helper':HELPER,'volume':VOLUME,'utc':time.time(),'result':json.loads(result),'source':63415361,'workers':8}
        (BASE/'direct_archive_launched.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
    else:
        row=rental(HELPER)
        print(json.dumps({k:row.get(k) for k in ('id','actual_status','status_msg','disk_usage','dph_total')}))
        if row['actual_status']!='running':return
        with connect(row) as c,c.open_sftp() as s:
            if a.action=='prepare-check':
                s.put(str(ROOT/'scripts/check_s6_archive_playability.py'),'/root/archive_transfer/policy_check.py')
                print(command(c,'PYTHONPATH=/archive/showdown_s6/six4685/runtime /venv/main/bin/python /root/archive_transfer/policy_check.py --help'))
                return
            for name in ('status.json','verified.json','failed.json','transfer.log'):
                try:
                    with s.open('/root/archive_transfer/'+name) as f:
                        size=f.stat().st_size;f.seek(max(0,size-3000));print(name+': '+f.read().decode())
                    if name!='transfer.log':s.get('/root/archive_transfer/'+name,str(BASE/('direct_'+name)))
                except FileNotFoundError:pass
            print(command(c,'df -h /archive; pgrep -af transfer.py || true'))
if __name__=='__main__':main()
