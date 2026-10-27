"""Resume the mu archive's existing prefix using four independent SSH byte ranges."""
import argparse,concurrent.futures,hashlib,json,shlex,subprocess,time
from pathlib import Path

FOLDER=Path(__file__).resolve().parents[1]/'artifacts/cfr69_mu_archive_20261027'
parser=argparse.ArgumentParser();parser.add_argument('--metadata',default='archive.json')
args=parser.parse_args()
META=json.loads((FOLDER/args.metadata).read_text())
assert Path(META['archive']).name==META['archive']
TARGET=FOLDER/META['archive']
REMOTE='/root/liars_poker/artifacts/mu_release_archive/'+META['archive']
PLAN=FOLDER/(META['archive']+'.ranges.json')

def main():
    TARGET.touch(exist_ok=True)
    if PLAN.exists():plan=json.loads(PLAN.read_text())
    else:
        start=TARGET.stat().st_size;size=META['bytes'];assert start<size
        boundaries=[start+(size-start)*i//4 for i in range(5)]
        plan=dict(sha256=META['sha256'],prefix=start,ranges=[dict(start=a,end=b) for a,b in zip(boundaries,boundaries[1:])])
        PLAN.write_text(json.dumps(plan,indent=2))
    assert plan['sha256']==META['sha256']
    def fetch(i):
        r=plan['ranges'][i];part=FOLDER/(META['archive']+f'.range_{i}.part');needed=r['end']-r['start']
        have=part.stat().st_size if part.exists() else 0
        assert 0<=have<=needed
        if have==needed:return part
        cmd=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
             '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=6','-p','25028','root@115.79.58.131',
             f'dd if={shlex.quote(REMOTE)} bs=1048576 iflag=skip_bytes,count_bytes skip={r["start"]+have} count={needed-have} status=none']
        with part.open('ab') as output:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            for b in iter(lambda:proc.stdout.read(1024*1024),b''):output.write(b)
            error=proc.stderr.read().decode(errors='replace');code=proc.wait()
        assert code==0,f'Range {i} exited {code}: {error}'
        assert part.stat().st_size==needed,(i,part.stat().st_size,needed)
        print(json.dumps(dict(range=i,complete=True,bytes=needed)),flush=True)
        return part
    t=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(fetch,range(4)))
    assert TARGET.stat().st_size==plan['prefix'],'Original download still changed'
    with TARGET.open('ab') as out:
        for p in parts:
            with p.open('rb') as f:
                for b in iter(lambda:f.read(1024*1024),b''):out.write(b)
    h=hashlib.sha256()
    with TARGET.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    assert TARGET.stat().st_size==META['bytes'] and h.hexdigest()==META['sha256'],'Transfer checksum mismatch'
    for p in parts:
        assert p.resolve().parent==FOLDER.resolve() and p.name.startswith(META['archive']+'.range_')
        p.unlink() # Only redundant temporary pieces created by this transfer utility.
    (FOLDER/(META['archive']+'.verified.json')).write_text(json.dumps(dict(bytes=META['bytes'],sha256=h.hexdigest(),verified=time.time(),method='Streaming SHA-256; no extraction'),indent=2))
    print(json.dumps(dict(complete=True,bytes=META['bytes'],seconds=time.time()-t,sha256=h.hexdigest())),flush=True)

if __name__=='__main__':main()
