"""User-authorized fallback: mount cheap storage on temporary direct-access host."""
import json,time,requests
from scripts.manage_old_research_transfer import client,BASE
from vastai.api.instances import create_instance,show_instances
from vastai.api.offers import search_offers

if __name__=='__main__':
    path=BASE/'direct_archive_helper.json'
    assert not path.exists(),'Helper already requested; inspect receipt instead of renting again'
    matches=json.loads((BASE/'alternative_storage_offers.json').read_text())
    pick=next(x for x in matches if x['offer']['id']==51372163)
    api=client();fresh=search_offers(api,query={'machine_id':{'eq':25531}},storage=20)
    assert not any(r.get('label')=='temporary_s6_archive_transfer_only_20261202' for r in show_instances(api)),'Helper exists; recover receipt first'
    offer=next(x for x in fresh if x['id']==51372163)
    assert offer['dph_total']<0.8 and pick['volume']['storage_cost']*350<10
    assert min(offer['avail_vol_size'],pick['volume']['disk_space'])>=350
    try:
        result=create_instance(api,offer['id'],image='vastai/pytorch:cuda-13.0.3-auto',disk=20,
            label='temporary_s6_archive_transfer_only_20261202',ssh=True,direct=True,
            create_volume=pick['volume']['id'],volume_size=350,mount_path='/archive',volume_label='showdown_s6_direct_archive_20261202',cancel_unavail=True)
    except requests.HTTPError as e:
        value=e.response.json();print(json.dumps({k:v for k,v in value.items() if k in ('msg','error','success')}));raise
    record={'utc':time.time(),'offer':offer['id'],'machine':25531,'volume_offer':pick['volume']['id'],
        'helper_hourly_estimate':offer['dph_total'],'volume_monthly_estimate':pick['volume']['storage_cost']*350,'result':{k:result[k] for k in ('success','new_contract') if k in result}}
    path.write_text(json.dumps(record,indent=2));print(json.dumps(record))
