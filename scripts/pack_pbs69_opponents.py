"""Stream only the four approved reference policies from local archives."""
import hashlib,json,tarfile
from pathlib import Path
import zstandard as zstd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs69_20261105';OUT.mkdir(exist_ok=True)
mu='artifacts/cfr69_mu_meta_20261026/solve_mu11/snapshot_04000/'
rho='artifacts/cfr69_rho07_extended_20261028/solve_rho07/snapshot_05000/'
suffix='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy/'
groups=[('artifacts/cfr69_mu_archive_20261027/mu_snapshots_logs_resume.tar.zst',
         {mu+n for n in ('opening.npy','response.npy','complete.json')}),
        ('artifacts/cfr69_rho_archive_20261029/rho_policies_evidence.tar.zst',
         {rho+n for n in ('p2_first.npy','p2_second_packed.npy','complete.json')}|
         {suffix+n for n in ('metadata.json','blobs.npz')})]
records=[]
class Reader:
    def __init__(self,f):self.f=f;self.h=hashlib.sha256()
    def read(self,n=-1):
        b=self.f.read(n);self.h.update(b);return b
with tarfile.open(OUT/'opponents.tar.gz','w:gz',compresslevel=1) as target:
    for archive,wanted in groups:
        with (ROOT/archive).open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
            with tarfile.open(fileobj=stream,mode='r|') as source:
                for member in source:
                    name=member.name.lstrip('./')
                    if name not in wanted:continue
                    assert member.isfile()
                    reader=Reader(source.extractfile(member));member.name=name
                    target.addfile(member,reader)
                    records.append(dict(path=name,bytes=member.size,sha256=reader.h.hexdigest()))
                    wanted.remove(name);print(name,flush=True)
                    if not wanted:break
        assert not wanted,wanted
    for tag in ('base_policy','j_policy'):
        folder=ROOT/'artifacts/cfr69_opening_rollout_bench_20261020'/tag
        for name in ('metadata.json','blobs.npz'):
            p=folder/name;target.add(p,arcname=p.relative_to(ROOT).as_posix())
            records.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,
                                sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(OUT/'opponents_manifest.json').write_text(json.dumps(records,indent=2))
print('PACKED', (OUT/'opponents.tar.gz').stat().st_size,flush=True)
