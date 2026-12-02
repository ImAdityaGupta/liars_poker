"""Compact reproducibility backup: selected M, inputs, labels and fit reports.

Excludes full checkpoints, playable opening tables, and reconstruction caches.
"""
import hashlib,json,tarfile,os,argparse,shutil
from pathlib import Path
import zstandard as zstd
from scripts.pbs_six_frontier_study import OUT,atomic,SOURCE

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8*2**20):h.update(block)
    return h.hexdigest()

def main(final=False):
    selection=json.loads((OUT/'matrix_selection.json').read_text());model=Path(selection['selected']['model'])
    assert model.resolve().is_relative_to(OUT.resolve()) and sha(model)==selection['selected']['sha256']
    paths=[model,OUT/'inputs_expanded.pt',OUT/'matrix_selection.json',OUT/'labels_audit.json',
           OUT/'expanded_inputs.json',OUT/'expanded/collection.json',OUT/'collection.json']
    paths+=list((OUT/'labels/e65536_u512/rows').glob('*.pt'))
    paths+=list(OUT.glob('fits/*/report.json'))
    if final:
        meta=json.loads((SOURCE/'manifest.json').read_text())
        original=SOURCE/meta['environment']['file'];copy=OUT/'backup_source_environment.pt'
        if not copy.exists():shutil.copyfile(original,copy)
        assert sha(copy)==meta['environment']['sha256']
        paths.append(copy)
        provenance=OUT/'backup_provenance';provenance.mkdir(exist_ok=True)
        shutil.copy2(SOURCE/'manifest.json',provenance/'source_manifest.json')
        # Explicit code roots only: never traverse runtime/artifacts, a symlink
        # back to the complete experiment tree. Preserve both the frozen branch
        # implementation and the current labeling/evaluation implementation.
        for label,base in (('branch_runtime',OUT/'runtime'),('study_runtime',OUT.parents[1])):
            for folder in ('scripts','liars_poker'):
                code_root=base/folder
                for p in code_root.rglob('*.py'):
                    if p.is_symlink() or not p.resolve().is_relative_to(code_root.resolve()):continue
                    target=provenance/label/p.relative_to(base)
                    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            for name in ('pyproject.toml','source_manifest.json','averaging_patch.json'):
                if (base/name).is_file():
                    target=provenance/label/name;target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(base/name,target)
        paths.extend(p for p in provenance.rglob('*') if p.is_file())
        paths.extend(p for p in (OUT/'reports.tar.gz',OUT/'reports_receipt.json',OUT/'branch_runtime.json') if p.exists())
        paths.extend(OUT.glob('*.log'))
        for pattern in ('fits/*/model.pt','expanded/frontiers.pt','refit_collection/frontiers.pt',
                        'refit_collection/collection.json','holdout/*.json','holdout/*.pt',
                        'labels/e65536_u512_holdout/rows/*.pt','branches/*/publication_*.json',
                        'branches/*/opening_*.pt','branches/*/complete.json','branches/*/training.jsonl',
                        'exact/*/*/p*/score.json','exact/*/*/p*/complete.json',
                        'exact/*/*/p*/frontier.pt','exact/*/*/p*/records/*.json','frontier_distribution_change.json',
                        'fit_generalization_diagnostics.json','game_control_pilot.json',
                        'stronger_teacher/*.json','stronger_teacher/*.pt','prefix_coverage.json','interval_sensitivity.json','search_cost_audit.json',
                        'refit_test/*.json','refit_test/*.pt','labels/e65536_u512_refit_test/rows/*.pt',
                        'concurrency_benchmark/*.json','concurrency_benchmark/*.pt','concurrency_benchmark/*.log'):
            paths.extend(OUT.glob(pattern))
    paths=list(dict.fromkeys(paths))
    atomic(OUT/'backup_size_review.json',dict(uncompressed_bytes=sum(p.stat().st_size for p in paths),
        largest=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size)
            for p in sorted(paths,key=lambda p:p.stat().st_size,reverse=True)[:25]]))
    # Exact-prefix range lists are large before compression but highly
    # repetitive. Bound both raw size and the actual laptop transfer; verification
    # streams members and never extracts these arrays into laptop memory.
    assert sum(p.stat().st_size for p in paths)<4*2**30,'Research backup exceeded its4GiB raw-data budget'
    assert len(list((OUT/'labels/e65536_u512/rows').glob('*.pt')))==6411
    manifest=dict(source_manifest_sha256=sha(SOURCE/'manifest.json'),
        files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    stem='research_backup_final' if final else 'research_backup'
    atomic(OUT/f'{stem}_manifest.json',manifest);paths.append(OUT/f'{stem}_manifest.json')
    dest=OUT/f'{stem}.tar.zst';temp=dest.with_suffix('.tmp')
    with temp.open('wb') as raw:
        with zstd.ZstdCompressor(level=3,threads=2).stream_writer(raw,closefd=False) as compressed:
            with tarfile.open(fileobj=compressed,mode='w|') as tar:
                for p in paths:tar.add(p,arcname=str(p.relative_to(OUT)),recursive=False)
        raw.flush();os.fsync(raw.fileno())
    temp.replace(dest)
    assert dest.stat().st_size<512*2**20,'Research backup exceeds512MiB transfer budget; review before download'
    receipt=dict(bytes=dest.stat().st_size,sha256=sha(dest),files=len(paths),
        uncompressed_bytes=sum(p.stat().st_size for p in paths),
        source='Research matrices, labeled data and small reports; excludes large opening policies and resumable state')
    atomic(OUT/f'{stem}_receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
