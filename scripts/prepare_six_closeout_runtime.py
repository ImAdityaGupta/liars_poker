"""Package only local Python dependencies of the closeout evaluator."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_closeout_20261201'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--g0',action='store_true');parser.add_argument('--duel',action='store_true');parser.add_argument('--gadgets',action='store_true');a=parser.parse_args()
    target=ROOT/'artifacts/pbs_six_gadgets_20261202' if a.gadgets else ROOT/'artifacts/pbs_six_duel_20261201' if a.duel else ROOT/'artifacts/pbs_six_g0_20261201' if a.g0 else OUT
    pending=['scripts.queue_six_closeout','scripts.check_six_closeout',
             'scripts.exact_six_frontier','scripts.check_six_frontier_references',
             'scripts.monitor_six_closeout','scripts.pack_six_closeout']
    if a.g0:pending+=['scripts.queue_six_g0','scripts.launch_six_g0']
    if a.duel:pending+=['scripts.queue_six_duel','scripts.launch_six_duel']
    if a.gadgets:pending+=['scripts.queue_six_gadgets','scripts.launch_six_gadgets']
    files=set()
    def add_module(name):
        if not name:return
        path=ROOT/Path(*name.split('.'))
        py=path.with_suffix('.py')
        if py.exists():pending.append(name)
        elif (path/'__init__.py').exists():pending.append(name+'.__init__')
    while pending:
        name=pending.pop();path=(ROOT/Path(*name.split('.'))).with_suffix('.py')
        if path in files:continue
        if not path.exists():raise FileNotFoundError(path)
        files.add(path)
        for parent in path.relative_to(ROOT).parents:
            init=ROOT/parent/'__init__.py'
            if init.exists() and init not in files:pending.append('.'.join((*parent.parts,'__init__')))
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        package=name.split('.')[:-1]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                for alias in node.names:add_module(alias.name)
            elif isinstance(node,ast.ImportFrom):
                base='.'.join(package[:len(package)-node.level+1]) if node.level else ''
                module='.'.join(v for v in (base,node.module) if v)
                add_module(module)
                for alias in node.names:
                    if alias.name!='*':add_module(module+'.'+alias.name)
            elif isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value.startswith('scripts.'):
                add_module(node.value)
    target.mkdir(exist_ok=True,parents=True)
    rows=[]
    archive=target/'runtime.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in sorted(files):
            rel=path.relative_to(ROOT).as_posix();raw=path.read_bytes()
            rows.append(dict(path=rel,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
            tar.add(path,arcname=rel)
    receipt=dict(files=rows,bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (target/'runtime_manifest.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(files=len(rows),bytes=receipt['bytes'],sha256=receipt['sha256'])))


if __name__=='__main__':main()
