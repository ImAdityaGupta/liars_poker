"""Read-only search for direct-access archive storage with temporary compute."""
import json
from scripts.manage_old_research_transfer import client,BASE
from vastai.api.offers import search_offers,search_volumes

api=client()
volumes=search_volumes(api,query={'disk_space':{'gte':350},'storage_cost':{'lte':0.06},'inet_down':{'gte':500}},limit=200,storage=350)
offers=search_offers(api,query={'machine_id':{'in':[v['machine_id'] for v in volumes]}},order=[['dph_total','asc']],limit=100,storage=15)
matches=[]
for o in offers:
    for v in volumes:
        if o['machine_id']==v['machine_id']:
            matches.append({'offer':o,'volume':v})
(BASE/'alternative_storage_offers.json').write_text(json.dumps(matches,indent=2))
for x in matches[:15]:
    o,v=x['offer'],x['volume']
    print(json.dumps({'offer':o['id'],'volume_offer':v['id'],'machine':o['machine_id'],'gpu':o['gpu_name'],'compute_hour':o['dph_total'],'storage_cost_gb_month':v.get('storage_cost'),'down_mbps':o['inet_down'],'up_mbps':o['inet_up'],'location':o['geolocation'],'ram':o['cpu_ram'],'duration_days':o['duration']/86400}))
print(json.dumps({'matched':len(matches),'gpu_offers':len(offers),'volume_offers':len(volumes)}))
