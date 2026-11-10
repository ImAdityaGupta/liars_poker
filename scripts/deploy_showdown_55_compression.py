"""Deploy only the compatible lossless storage path and migrate paused 5v5."""
from pathlib import Path
import subprocess,tarfile,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
archive=ROOT/'artifacts/showdown_55_compression.tar.gz'
files=['liars_poker/training/prefix_storage.py','scripts/showdown_retention.py','scripts/compress_showdown_55_policies.py','tests/test_prefix_storage.py']
with tarfile.open(archive,'w:gz') as tar:
    for file in files:tar.add(ROOT/file,arcname=file)
prefix=(ROOT/'liars_poker/training/hybrid_prefix.py').read_text()
export=prefix[prefix.index('    def export(self,directory):'):prefix.index('\n\nclass PrefixModel')]
queue=(ROOT/'liars_poker/eval/neural_snapshot_queue.py').read_text()
fingerprint=queue[queue.index("    identity=directory/'prefix_identity.json'"):queue.index('    files = tuple(',queue.index('def fingerprint'))]
opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
subprocess.run(['scp',*opts,'-P','19239',str(archive),'root@175.155.64.241:/tmp/showdown_55_compression.tar.gz'],check=True)
code='EXPORT='+repr(export)+'\nFINGERPRINT='+repr(fingerprint)+'\nDIGEST='+repr(hashlib.sha256(archive.read_bytes()).hexdigest())+'\n'+r'''
import pathlib,subprocess,sys,tarfile,hashlib,fcntl,json
repo=pathlib.Path('/root/liars_poker');root=repo/'artifacts/showdown_rank6_hybrid34_20261029'
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((root/'rotation.json').read_text())['stage']=='disk_space_required'
    p=pathlib.Path('/tmp/showdown_55_compression.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()==DIGEST
    with tarfile.open(p) as tar:tar.extractall(repo,filter='data')
    p=repo/'liars_poker/training/hybrid_prefix.py';s=p.read_text()
    start=s.index('    def export(self,directory):');end=s.index('\n\nclass PrefixModel',start)
    s=s[:start]+EXPORT+s[end:]
    old="    state=torch.load(path,map_location='cpu',weights_only=True)"
    assert old in s
    s=s.replace(old,"    from liars_poker.training.prefix_storage import load_prefix\n    state=load_prefix(directory)")
    p.write_text(s)
    p=repo/'liars_poker/eval/neural_snapshot_queue.py';s=p.read_text()
    anchor='def fingerprint(directory: Path) -> str:\n'
    assert anchor in s and 'prefix_identity.json' not in s
    p.write_text(s.replace(anchor,anchor+FINGERPRINT,1))
    subprocess.run([sys.executable,'-m','pytest','tests/test_prefix_storage.py','-q','-p','no:cacheprovider'],cwd=repo,check=True)
cmd=f'cd {repo} && {sys.executable} -u scripts/compress_showdown_55_policies.py >{root}/compression_55.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_55_compression',cmd],check=True)
print('Verified storage support; started lossless migration and automatic resume',flush=True)
'''
subprocess.run(['ssh',*opts,'-p','19239','root@175.155.64.241','/venv/main/bin/python -'],input=code,text=True,check=True)
