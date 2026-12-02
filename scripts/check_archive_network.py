"""Read filtered transfer counters, excluding credentials and connection material."""
import json
from scripts.manage_six_g0 import cli
for row in json.loads(cli('show','instances','--raw')):
    if row['id']==63415361:
        print(json.dumps({'field_names': sorted(row)}))
        print(json.dumps({k:v for k,v in row.items() if k in ('id','status_msg','copy_status','disk_usage','machine_id','host_id') or k.startswith('inet_')}))
