"""Bundle only Python import dependencies and native sources for the workers."""
import ast
from pathlib import Path
import tarfile
root=Path(__file__).resolve().parents[1]
pending=['scripts.benchmark_cfr69_machine','scripts.check_cfr69_machine_environment',
         'scripts.check_cfr69_mu_port','scripts.benchmark_cfr69_p2_four_claim','scripts.evaluate_cfr69_r']
files=set(root.joinpath('liars_poker').rglob('*.py'));seen=set()
while pending:
    mod=pending.pop()
    if mod in seen:continue
    seen.add(mod);path=root/Path(*mod.split('.')).with_suffix('.py')
    if not path.exists():continue
    files.add(path)
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
        if isinstance(node,ast.Import):pending += [x.name for x in node.names if x.name.startswith('scripts.')]
        elif isinstance(node,ast.ImportFrom) and node.module:
            if node.module.startswith('scripts.'):pending.append(node.module)
            elif node.module=='scripts':pending += ['scripts.'+x.name for x in node.names]
files.update(root/'scripts/native'/n for n in ['cfr69_d1_score.cpp','cfr69_four_store.cpp'])
files.add(root/'scripts/setup_cfr69_machine_benchmark.sh')
dest=root/'artifacts/cfr69_machine_bench_20261026/code.tgz'
with tarfile.open(dest,'w:gz') as out:
    for f in sorted(files):out.add(f,arcname=f.relative_to(root))
print(len(files),dest.stat().st_size)
