"""Run on the active VM: select only manifest files from the stopped host rsync.

The private transfer key is newly generated here; laptop credentials are never copied.
"""
import concurrent.futures,hashlib,io,json,os,shlex,subprocess,sys,tarfile,time
from pathlib import Path
import zstandard
BASE=Path('/root/liars_poker/artifacts/old_research_selected_20261202')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    spec=json.loads((BASE/'transport.json').read_text());dst=BASE/'files';dst.mkdir(exist_ok=True)
    selection=json.loads((BASE/'selection.json').read_text())['copy']
    names=(BASE/'files.txt').read_text().splitlines()
    assert len(names)==46583 and names==[r['path'] for r in selection]
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
    assert sum(r['bytes'] for r in selection)==5748924837
    auth=[] if os.environ.get('SSH_AUTH_SOCK') else ['-i',str(BASE/'transfer_key'),'-o','IdentitiesOnly=yes']
    ssh=shlex.join(['ssh',*auth,'-p',str(spec['src_port']),'-o','StrictHostKeyChecking=accept-new','-o','BatchMode=yes','-o','ConnectTimeout=20'])
    args=['rsync','-rlt','--partial','--timeout=120','--files-from='+str(BASE/'files.txt'),'-e',ssh,
          'vastai_kaalia@'+spec['src_addr']+'::C.61054688/root/liars_poker/',str(dst)+'/']
    (BASE/'status.json').write_text(json.dumps(dict(stage='selective_pull',utc=time.time())))
    dry=subprocess.run(args[:1]+['--dry-run','--stats']+args[1:],check=True,timeout=300,capture_output=True,text=True)
    (BASE/'dry_run.txt').write_text(dry.stdout+dry.stderr)
    import re
    total=re.search(r'Total file size: ([\d,]+) bytes',dry.stdout)
    assert total and int(total[1].replace(',',''))==5748924837,'Dry run exceeds selected payload or files changed'
    # Eight disjoint manifests: no two workers can write the same destination.
    # Existing full files are skipped by rsync; an interrupted file is verified
    # while appending. This avoids a single high-latency stream dominating hours.
    groups=[[] for _ in range(8)];sizes=[0]*8
    for row in sorted(selection,key=lambda r:-r['bytes']):
        i=min(range(8),key=lambda j:sizes[j]);groups[i].append(row['path']);sizes[i]+=row['bytes']
    def transfer(i):
        listing=BASE/f'files_{i}.txt';listing.write_text('\n'.join(sorted(groups[i]))+'\n')
        worker=[x if not x.startswith('--files-from=') else '--files-from='+str(listing) for x in args]
        worker.insert(1,'--append-verify')
        with (BASE/f'rsync_{i}.log').open('a') as log:
            for attempt in range(4):
                result=subprocess.run(worker,timeout=4*3600,stdout=log,stderr=log)
                if result.returncode==0:break
                if attempt==3:result.check_returncode()
                time.sleep(10)
        return i
    # This stopped host closes concurrent daemon sessions. Keep disjoint lists
    # for resumability, but serialize them on this host; retry transient closes.
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        futures=[pool.submit(transfer,i) for i in range(8)]
        for completed in concurrent.futures.as_completed(futures):
            completed.result()
            (BASE/'status.json').write_text(json.dumps(dict(stage='selective_parallel_pull',completed_streams=sum(f.done() for f in futures),streams=8,utc=time.time())))
    rows=[];mismatches=[]
    for row in selection:
        p=dst/row['path'];assert p.is_file() and not p.is_symlink(),p
        assert p.stat().st_size==row['bytes'],p
        sha=digest(p);rows.append(dict(path=row['path'],bytes=row['bytes'],sha256=sha))
        if row.get('historical_source_sha256') and sha!=row['historical_source_sha256']:mismatches.append(row['path'])
    (BASE/'transfer_verified.json').write_text(json.dumps(dict(files=rows,historical_hash_mismatches=mismatches),indent=2))
    (BASE/'status.json').write_text(json.dumps(dict(stage='packing',files=len(rows),utc=time.time())))
    archive=BASE/'old_research_selected.tar.zst';tmp=archive.with_suffix('.tmp')
    with tmp.open('wb') as out,zstandard.ZstdCompressor(level=3,threads=2).stream_writer(out) as z,tarfile.open(fileobj=z,mode='w|') as tar:
        for row in rows:tar.add(dst/row['path'],arcname=row['path'],recursive=False)
        tar.add(BASE/'transfer_verified.json',arcname='RETENTION_MANIFEST.json',recursive=False)
    tmp.replace(archive)
    assert archive.stat().st_size<6*2**30,'Archive exceeds laptop transfer cap'
    receipt=dict(stage='ready_for_download',bytes=archive.stat().st_size,sha256=digest(archive),files=len(rows),historical_hash_mismatches=mismatches,utc=time.time())
    (BASE/'archive_ready.json').write_text(json.dumps(receipt,indent=2));(BASE/'status.json').write_text(json.dumps(receipt))
    print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='key':
        BASE.mkdir(parents=True,exist_ok=True)
        if not (BASE/'transfer_key').exists():subprocess.run(['ssh-keygen','-t','ed25519','-N','','-C','old-research-copy-20261202','-f',str(BASE/'transfer_key')],check=True,stdout=subprocess.DEVNULL)
        print((BASE/'transfer_key.pub').read_text().strip())
    elif len(sys.argv)>1 and sys.argv[1]=='launch':
        with (BASE/'worker.log').open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:
        try:main()
        except Exception:
            import traceback
            (BASE/'status.json').write_text(json.dumps(dict(stage='failed',error=traceback.format_exc(),utc=time.time())))
            raise
