"""Bundle mu entry points and their local imports for the dedicated worker."""
import ast,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
entries=['prepare_cfr69_mu','check_cfr69_mu_pipeline','run_cfr69_mu_meta','monitor_cfr69_mu',
         'evaluate_cfr69_mu','optimize_cfr69_mu_early','benchmark_cfr69_p2_four_claim',
         'run_cfr69_nested_table_first']
pending=['scripts.'+n for n in entries];seen=set();files=set(root.joinpath('liars_poker').rglob('*.py'))
while pending:
    mod=pending.pop()
    if mod in seen:continue
    seen.add(mod);p=root/Path(*mod.split('.')).with_suffix('.py')
    if not p.exists():continue
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
        if isinstance(node,ast.Import):pending += [x.name for x in node.names if x.name.startswith('scripts.')]
        elif isinstance(node,ast.ImportFrom) and node.module:
            if node.module.startswith('scripts.'):pending.append(node.module)
            elif node.module=='scripts':pending += ['scripts.'+x.name for x in node.names]
files.add(root/'scripts/start_cfr69_mu.sh')
dest=root/'artifacts/cfr69_machine_bench_20261026/mu_code.tgz'
with tarfile.open(dest,'w:gz') as out:
    for f in sorted(files):out.add(f,arcname=f.relative_to(root))
print(len(files),dest.stat().st_size)
