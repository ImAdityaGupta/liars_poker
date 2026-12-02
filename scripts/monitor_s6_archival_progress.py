"""Read-only 15-minute archival check-ins, persisted locally until retirement.

No copies, deletion or lifecycle changes. The separate verified finalizer owns
retirement. Keep this laptop awake/connected for the monitor to operate.
"""
import argparse,json,subprocess,sys,time
from pathlib import Path
from scripts.manage_six_g0 import ROOT,rental,connect,command
from scripts.manage_old_research_transfer import BASE

def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}

def check():
    state=read(BASE/'retirement_status.json')
    row=dict(utc=time.time(),retirement=state,roundtrip=read(BASE/'roundtrip_status.json'),
             direct_transfer=read(BASE/'direct_status.json'),
             old_laptop=read(ROOT/'artifacts/old_research_backup_20261202/verified.json'))
    if state.get('stage') not in ('all_three_5090s_retired','all_three_5090s_stopped_disks_retained'):
        try:
            vm=rental(63415361)
            row['outbound_billed']=vm.get('inet_up_billed');row['copy_status']=vm.get('status_msg')
            with connect(vm) as c:
                row['remote']=command(c,'date -u; du -sb /root/liars_poker/artifacts/old_research_selected_20261202/files /root/liars_poker/artifacts/s6_storage_20261202/restore; cat /root/liars_poker/artifacts/old_research_selected_20261202/status.json',timeout=60)
        except Exception as exc:row['check_error']=type(exc).__name__
    with (BASE/'quarter_hour_checks.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
    temp=BASE/'quarter_hour_latest.tmp';temp.write_text(json.dumps(row,indent=2));temp.replace(BASE/'quarter_hour_latest.json')
    print(json.dumps(row),flush=True)
    return state.get('stage') in ('all_three_5090s_retired','all_three_5090s_stopped_disks_retained')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--once',action='store_true');a=p.parse_args()
    if a.launch:
        with (BASE/'quarter_hour_monitor.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_s6_archival_progress'],cwd=ROOT,
                stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps({'pid':child.pid,'interval_seconds':900}))
    else:
        while True:
            if check() or a.once:break
            time.sleep(900)
