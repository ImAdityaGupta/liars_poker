"""Restart only the owned archive copy; originals and existing copied files stay.

Call with the read-back monitor stopped. Serializes the upload before restore.
"""
import json,time
import requests
from scripts.manage_old_research_transfer import client,BASE
from scripts.manage_six_g0 import rental
from vastai.api.storage import copy,cancel_copy

api=client();receipt={'utc':time.time(),'outbound_before':rental(63415361).get('inet_up_billed'),'cancel':{}}
for dst in (63415361,'V.63635990'):
    try:receipt['cancel'][dst]=cancel_copy(api,dst)
    except requests.HTTPError as e:
        value=e.response.json()
        print(json.dumps({'destination':dst,'http_status':e.response.status_code,'error':{k:v for k,v in value.items() if k in ('msg','error','success')}}))
        if dst=='V.63635990' and value.get('error')=='invalid_args':
            receipt['cancel'][dst]={'unsupported_by_provider':True}
        else:raise
time.sleep(3)
receipt['request']=copy(api,'C.63415361','V.63635990',
    '/root/liars_poker/artifacts/s6_storage_20261202/payload/','/showdown_s6/')
assert receipt['request'].get('success')
(BASE/'serialized_upload_restart.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'upload_requested':True,'source_preserved':True,'utc':receipt['utc']}))
