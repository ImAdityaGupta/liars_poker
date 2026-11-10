"""Deploy the authorized continuation-VM storage migration only."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]
FILES=['liars_poker/training/prefix_storage.py','liars_poker/training/hybrid_prefix.py',
 'liars_poker/eval/neural_snapshot_queue.py','scripts/showdown_four_meta_core.py',
 'scripts/run_showdown_four_meta.py','scripts/showdown_meta_storage.py',
 'scripts/showdown_meta_checkpoint.py','scripts/showdown_retention.py',
 'scripts/queue_showdown_long_solve.py','scripts/run_showdown_publication_loop.py',
 'scripts/maintain_showdown_continuation_storage.py','tests/test_prefix_storage.py',
 'tests/test_showdown_retention.py','tests/test_showdown_meta_storage.py','tests/test_showdown_meta_checkpoint.py',
 'scripts/showdown_meta_monitor_v2.py','visuals/showdown_meta_dashboard.html',
 'scripts/finalize_showdown_storage_upgrade.py','scripts/inspect_showdown_hybrid_coverage.py',
 'scripts/benchmark_showdown_gpu_diagnostic.py']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    archive=ROOT/'artifacts/showdown_storage_upgrade.tar.gz'
    with tarfile.open(archive,'w:gz') as out:
        for name in FILES:out.add(ROOT/name,arcname=name)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    subprocess.run(['scp',*opts,'-P','29368',str(archive),'root@ssh3.vast.ai:/tmp/showdown_storage_upgrade.tar.gz'],check=True,timeout=90)
    remote=f'''
import hashlib,tarfile,pathlib,subprocess,json
p=pathlib.Path('/tmp/showdown_storage_upgrade.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}
root=pathlib.Path('/root/liars_poker')
state=json.loads((root/'artifacts/showdown_2v5_meta_20261031/rotation.json').read_text())
assert state['stage']=='resource_limit',state
with tarfile.open(p) as a:a.extractall(root,filter='data')
subprocess.run(['/venv/main/bin/python','-m','pytest','tests/test_prefix_storage.py','tests/test_showdown_retention.py','tests/test_showdown_meta_storage.py','tests/test_showdown_meta_checkpoint.py','-q','--basetemp=/tmp/showdown_storage_tests'],cwd=root,check=True)
cmd='cd /root/liars_poker && /venv/main/bin/python -u scripts/maintain_showdown_continuation_storage.py --apply >> artifacts/showdown_2v5_meta_20261031/storage_migration.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_storage_maintenance',cmd],check=True)
print('Storage migration launched',flush=True)
'''
    if args.finalize:
        start=remote.index("cmd='cd /root/liars_poker")
        remote=remote[:start]+"subprocess.run(['/venv/main/bin/python','scripts/finalize_showdown_storage_upgrade.py'],cwd=root,check=True)\n"
    subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=remote,text=True,check=True,timeout=180)

if __name__=='__main__':main()
