"""Bundle this experiment and its Python imports, without artifacts or secrets."""
import ast,tarfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
pending=[root/'scripts'/x for x in ('run_cfr_plus_18_root_o4_followup.py','check_cfr18e_ramp8m.py',
    'evaluate_cfr_plus_18_fit_snapshot.py','supervise_cfr18e_ramp8m.py','monitor_cfr18e_ramp8m.py')]
files=set(root.glob('liars_poker/**/*.py'))
while pending:
    p=pending.pop()
    if p in files or not p.is_file():continue
    files.add(p)
    for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
        names=[]
        if isinstance(node,ast.ImportFrom):
            if node.module=='scripts':names=['scripts.'+a.name for a in node.names]
            elif node.module and node.module.startswith('scripts.'):names=[node.module]
        elif isinstance(node,ast.Import):names=[a.name for a in node.names if a.name.startswith('scripts.')]
        pending.extend(root/Path(*name.split('.')).with_suffix('.py') for name in names)
files.update(root/'tests'/x for x in ('test_exact_action.py','test_exact_action_solvers.py','test_exact_call_averaging.py'))
files.add(root/'pyproject.toml')
output=root/'artifacts/cfr18e_ramp8m_setup/code.tgz';output.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(output,'w:gz') as archive:
    for p in sorted(files):archive.add(p,arcname=p.relative_to(root))
print(f'{len(files)} files, {output.stat().st_size} bytes')
