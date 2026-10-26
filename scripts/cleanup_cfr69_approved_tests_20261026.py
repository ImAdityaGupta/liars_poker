"""One-off, explicitly approved test-payload cleanup; retain logs and metadata."""
import json
import shutil
from pathlib import Path

ROOT = Path('/root/liars_poker/artifacts').resolve()
DIRECTORIES = [
    'cfr69_q_four_solver_20261024/menu11/benchmark_only_policy',
    'cfr69_q_four_solver_20261024/final_micro2_threads32/benchmark_only_policy',
    'cfr69_r_checks_20261024/b_equivalent',
    'cfr69_hybrid_p2_smoke_20261026/snapshots',
    'cfr69_hybrid_p2_checks_20261026/published',
    'cfr69_guarded_first_response_v2_20261020/responder_choice_cache',
]
PRESERVE = {'.json', '.jsonl', '.log', '.csv', '.txt', '.md'}


def main():
    targets = list((ROOT/'cfr69_q_four_claim_pilot_20261024').glob('*/values.npy'))
    targets.append(ROOT/'cfr69_hybrid_p2_smoke_20261026/latest_checkpoint.pt.zst')
    preserved = []
    for relative in DIRECTORIES:
        directory = ROOT/relative
        assert directory.resolve() == directory and directory.is_relative_to(ROOT)
        for path in directory.rglob('*'):
            if path.is_file():
                if path.suffix.lower() in PRESERVE:
                    preserved.append(str(path.relative_to(ROOT)))
                else:
                    targets.append(path)
    targets = sorted(set(targets))
    for path in targets:
        assert path.resolve() == path and path.is_relative_to(ROOT)
        assert not path.is_symlink()
    record = dict(approved_groups=DIRECTORIES, preserved=preserved,
                  free_before=shutil.disk_usage(ROOT).free,
                  files=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                              allocated=p.stat().st_blocks*512)
                         for p in targets if p.exists()])
    report = ROOT/'cleanup_approved_test_payloads_20261026.json'
    if report.exists():
        raise RuntimeError('Cleanup record already exists; inspect before rerunning')
    report.write_text(json.dumps(record, indent=2))
    for path in targets:
        path.unlink(missing_ok=True)
    assert all(not p.exists() for p in targets)
    assert all((ROOT/p).exists() for p in preserved)
    record.update(complete=True, free_after=shutil.disk_usage(ROOT).free)
    report.write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(files_deleted=len(record['files']), metadata_preserved=len(preserved),
                          reclaimed_gib=(record['free_after']-record['free_before'])/1024**3,
                          free_gib=record['free_after']/1024**3, report=str(report))))


if __name__ == '__main__':
    main()
