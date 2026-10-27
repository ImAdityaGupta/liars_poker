"""Verify and archive an already paused 18e run; never stops/destroys a VM."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import ast
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.algo.cfr_discount_tabular import TabularDiscountTrainer
from liars_poker.serialization import load_policy
from liars_poker.infoset import InfoSet


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    a = ap.parse_args()
    run = a.root.resolve(); archive = a.archive.resolve()
    assert run.is_relative_to(ROOT/'artifacts')
    state = json.loads((run/'supervisor.json').read_text())
    summary = json.loads((run/'ramp8m/summary.json').read_text())
    assert state['status'] == summary['status'] == 'paused'
    for pid in [state['pid']] + [x['pid'] for x in state['children'].values()]:
        proc = Path(f'/proc/{pid}/cmdline')
        if proc.exists():
            command = proc.read_bytes()
            assert b'supervise_cfr18e' not in command and b'run_cfr_plus_18_root_o4_followup' not in command, pid
    assert not list((run/'ramp8m/policy_snapshots').glob('*/FIT_INPUT.pt')), 'Pending refit requires preservation'
    scores = [json.loads(s) for s in (run/'ramp8m/evaluations.jsonl').read_text().splitlines()]
    best = min((s for s in scores if s['policy_kind']=='o4'), key=lambda s:s['exploitability'])
    print(json.dumps({'stage':'best_snapshot','best':best}), flush=True)
    torch.set_num_threads(1)
    trainer = TabularDiscountTrainer.load_fork_checkpoint(run/'ramp8m/latest_checkpoint.pt')
    assert trainer.spec.allow_exact and trainer.iteration == summary['iteration']
    assert trainer._experiment_progress['iteration'] == trainer.iteration
    assert not trainer._experiment_progress.get('pending_snapshot')
    validation = dict(iteration=trainer.iteration, spec=trainer.spec.to_dict(),
        experiment_progress=trainer._experiment_progress,
        strategy_buffers=[dict(size=b.size,seen=b.seen) for b in trainer.strategy_buffers])
    del trainer
    policy, spec = load_policy(best['policy_dir'])
    assert spec.allow_exact
    row = policy.action_probs(InfoSet(0,(1,2),()))
    assert abs(sum(row.values())-1)<1e-6
    print(json.dumps({'stage':'restore_verified','validation':validation}),flush=True)
    (run/'archive_environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    files = set(p for p in run.rglob('*') if p.is_file() and p.name!='archive_manifest.json')
    files.update(ROOT.glob('liars_poker/**/*.py'))
    pending = [ROOT/'scripts'/n for n in ('run_cfr_plus_18_root_o4_followup.py',
        'supervise_cfr18e_ramp8m.py','monitor_cfr18e_ramp8m.py','evaluate_cfr_plus_18_fit_snapshot.py',
        'check_cfr18e_ramp8m.py','analyze_cfr18e_policy_tails.py','inspect_cfr18e_early_probabilities.py',
        'archive_cfr18e_paused.py')]
    while pending:
        p = pending.pop()
        if p in files or not p.is_file(): continue
        files.add(p)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            names=[]
            if isinstance(node,ast.ImportFrom):
                if node.module=='scripts': names=['scripts.'+x.name for x in node.names]
                elif node.module and node.module.startswith('scripts.'): names=[node.module]
            elif isinstance(node,ast.Import): names=[x.name for x in node.names if x.name.startswith('scripts.')]
            pending.extend(ROOT/Path(*n.split('.')).with_suffix('.py') for n in names)
    for pattern in ('artifacts/cfr18e_policy_tails_*/**/*.json','artifacts/cfr18e_early_probabilities.json',
                    'artifacts/cfr18e_smoke/*.json','tests/test_exact*.py','pyproject.toml','requirements*.txt'):
        files.update(p for p in ROOT.glob(pattern) if p.is_file())
    assert not any(p.is_symlink() for p in files)
    manifest = dict(instance_id=57888713,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        best_o4=best,paused_summary=summary,checkpoint_validation=validation,
        files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(files)])
    (run/'archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    files.add(run/'archive_manifest.json')
    print(json.dumps({'stage':'packing','files':len(files),'bytes':sum(p.stat().st_size for p in files)}),flush=True)
    archive.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for p in sorted(files): tar.add(p,arcname=p.relative_to(ROOT),recursive=False)
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest(archive),files=len(files))
    archive.with_suffix(archive.suffix+'.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'stage':'complete',**result}),flush=True)


if __name__=='__main__':main()
