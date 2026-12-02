"""Read-only filtered rental status; never prints credentials or changes state."""
import json
from pathlib import Path
from scripts.manage_six_g0 import cli, connect, command


def main():
    rows = json.loads(cli('show','instances','--raw'))
    results = []
    for row in rows:
        if '5090' not in str(row.get('gpu_name', '')):
            continue
        keys = ('id','label','actual_status','intended_status','gpu_name','disk_space',
                'disk_usage','dph_total','storage_total_cost','end_date')
        result = {key:row.get(key) for key in keys}
        if row['id'] in (61054688,63261329,63415361) and row.get('actual_status') == 'running':
            try:
                with connect(row) as c:
                    result['gpu_processes'] = command(c,'nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader',timeout=30)
                    result['processes'] = command(c,'ps -eo pid,etime,args',timeout=30)
            except Exception as error:
                result['inspection_error'] = type(error).__name__
        results.append(result)
    out = Path('artifacts/six_retirement_plan_20261201/rentals_live_20261202.json')
    out.write_text(json.dumps(results,indent=2))
    for result in results:
        preview = dict(result)
        if 'processes' in preview:
            preview['processes'] = '\n'.join(line for line in preview['processes'].splitlines()
                if any(k in line for k in ('queue_six','run_six','python -u','python scripts','python -m scripts')))[:5000]
        print(json.dumps(preview),flush=True)


if __name__ == '__main__': main()
