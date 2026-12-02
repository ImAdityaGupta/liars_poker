"""User-authorized retirement of exactly three archived S6 research rentals.

No volume or helper destruction. Verify preserved receipts and laptop bytes
before allowing the separately requested destroy action.
"""
import argparse,hashlib,json,time
from pathlib import Path
from scripts.manage_six_g0 import ROOT,cli

BASE=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'
IDS=(61054688,63261329,63415361)
VOLUME=63649536
HELPER=63649537

def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,value):(BASE/name).write_text(json.dumps(value,indent=2))

def live():
    rows={r['id']:r for r in json.loads(cli('show','instances','--raw'))}
    volume=next(v for v in json.loads(cli('show','volumes','--raw')) if v['id']==VOLUME)
    assert volume['machine_id']==25531 and volume['status'] not in ('error','deleted','destroyed'),volume['status']
    assert HELPER in rows and rows[HELPER]['machine_id']==25531
    for i in IDS:
        if i not in rows:continue
        r=rows[i]
        assert r['gpu_name']=='RTX 5090' and r['actual_status']=='exited' and r['intended_status']=='stopped'
        assert r['machine_id']!=volume['machine_id']
    return rows,volume

def verify():
    cert=read(BASE/'retirement_certificate.json')
    assert cert['volume']==VOLUME and set(cert['instances'])==set(IDS)|{HELPER}
    for name,expected in cert['gates'].items():
        path=BASE/(name+'.json');assert sha(path)==expected,name
        assert read(path)['passed'],name
    assert sha(BASE/'MANIFEST.json')==cert['primary_manifest_sha256']
    stored=read(BASE/'direct_archive_verified.json')
    assert stored['bytes']==240914042237 and stored['files']==1702 and stored['volume']==VOLUME
    assert 'V.63649536' in stored['mount']
    checked=[]
    for r in read(BASE/'local_preservation_verified.json')['files']:
        p=ROOT/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
        checked.append(r)
    old=ROOT/'artifacts/old_research_backup_20261202'
    receipt=read(old/'verified.json');p=old/'old_research_selected.tar.zst'
    assert receipt['stage']=='archive_verified' and receipt['files']==46583
    assert p.stat().st_size==receipt['bytes'] and sha(p)==cert['old_laptop_archive_sha256']==receipt['sha256']
    checked.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':receipt['sha256']})
    audit=read(BASE/'old_status_difference_verified.json')
    assert audit['independent_source_read_matches'] and receipt['historical_hash_mismatches']==[audit['path']]
    assert next(r['sha256'] for r in read(old/'manifest.json')['files'] if r['path']==audit['path'])==audit['sha256']
    for r in read(old/'supplement_verified.json')['files']:
        p=old/'supplement'/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
        checked.append({'path':str(p.relative_to(ROOT)),**{k:r[k] for k in ('bytes','sha256')}})
    rows,volume=live();assert all(i in rows for i in IDS)
    report={'passed':True,'utc':time.time(),'authorized_destroy_instances':list(IDS),
            'preserved_volume':VOLUME,'preserved_helper':HELPER,'certificate_sha256':sha(BASE/'retirement_certificate.json'),
            'fresh_local_files':len(checked),'fresh_local_bytes':sum(r['bytes'] for r in checked),'files':checked,
            'volume_status':volume['status'],'volume_machine_id':volume['machine_id'],
            'instances':[{k:rows[i][k] for k in ('id','machine_id','gpu_name','actual_status','intended_status')} for i in IDS]}
    write('destruction_preflight_verified.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='files'}),flush=True)

def destroy():
    proof=read(BASE/'destruction_preflight_verified.json')
    assert proof['passed'] and time.time()-proof['utc']<1800
    assert proof['authorized_destroy_instances']==list(IDS)
    assert sha(BASE/'retirement_certificate.json')==proof['certificate_sha256']
    rows,_=live()
    for i in IDS:
        if i not in rows:continue
        result=cli('destroy','instance',i,'--yes')
        assert 'Aborted' not in result,'Provider did not accept destruction'
        write(f'destroy_{i}.json',{'instance':i,'response':result,'utc':time.time()})
        print(json.dumps({'destroy_requested':i,'response':result.strip()}),flush=True)
    deadline=time.monotonic()+180
    while True:
        rows,volume=live()
        if not any(i in rows for i in IDS):break
        assert time.monotonic()<deadline,'Destruction submitted but confirmation pending'
        time.sleep(10)
    result={'passed':True,'destroyed_instances':list(IDS),'preserved_volume':VOLUME,'preserved_helper':HELPER,'utc':time.time()}
    write('destruction_confirmed.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','destroy']);a=p.parse_args()
    verify() if a.action=='verify' else destroy()
