"""Bundle research modules plus their local imports, not experiment artifacts."""
import ast,tarfile,subprocess,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('port');a=p.parse_args()
paths=set((root/'scripts').glob('pbs*.py'))
paths.update(root/'scripts'/n for n in ['run_pbs_seat_dual.py','monitor_pbs_seat_dual.py','prepare_pbs_seat_initial.py','probe_pbs_seat_gpu.py'])
paths={p for p in paths if p.exists()};queue=list(paths)
while queue:
    f=queue.pop()
    for node in ast.walk(ast.parse(f.read_text(encoding='utf-8-sig'))):
        names=([node.module] if isinstance(node,ast.ImportFrom) and node.module else [v.name for v in node.names] if isinstance(node,ast.Import) else [])
        for name in names:
            if name.startswith('scripts.'):
                path=root/(name.replace('.','/')+'.py')
                if path.exists() and path not in paths:paths.add(path);queue.append(path)
paths.update((root/'liars_poker').rglob('*.py'))
paths.add(root/'tests/test_pbs_seat_search.py')
archive=root/'artifacts/pbs_seat_code_20261110.tar.gz';archive.parent.mkdir(exist_ok=True)
with tarfile.open(archive,'w:gz') as tar:
    for path in sorted(paths):tar.add(path,arcname=path.relative_to(root))
opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=20']
subprocess.run(['scp',*opts,'-P',a.port,str(archive),f'root@{a.host}:/root/pbs_seat_code.tar.gz'],check=True)
subprocess.run(['ssh',*opts,'-p',a.port,f'root@{a.host}','tar -xzf /root/pbs_seat_code.tar.gz -C /root/liars_poker'],check=True)
print(f'Deployed {len(paths)} files, {archive.stat().st_size} bytes')
