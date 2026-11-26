"""Small evidence archive only. Preserve all original VM artifacts in place."""
import argparse,hashlib,json,tarfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'artifacts/pbs_surrogate_20261120'


def main(write=False):
    files=[p for p in STUDY.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.log')]
    scripts=('pbs_surrogate_attacker','run_pbs_surrogate_audit','run_pbs_surrogate_confirmation',
        'pbs_ragged_reply','run_pbs_short_reply_screen','run_pbs_prefix_control',
        'run_pbs_short_hybrid_calibration','pbs_refined_attacker','run_pbs_refinement_screen',
        'run_pbs_refinement_budget','pbs_sparse_opening_rows','extract_pbs_attacker_beliefs',
        'run_pbs_particle_refinement','run_pbs_query_batch_screen','pbs_known_opening_attack',
        'run_pbs_known_opening_attack','run_pbs_handoff_failure_audit','report_pbs_affordable',
        'report_pbs_affordable_followup','monitor_pbs_affordable','archive_pbs_affordable_study','publish_pbs_affordable')
    files += [ROOT/'scripts'/f'{s}.py' for s in scripts]
    files += [ROOT/'tests'/f'test_{s}.py' for s in ('pbs_surrogate_attacker','pbs_surrogate_controls',
        'pbs_ragged_reply','pbs_sparse_opening_rows','pbs_known_opening_attack')]
    files += [ROOT/'docs/experiments/showdown_rank6/2026-11-20_01-47-00_affordable_attacker_study.md',
        ROOT/'docs/figures/pbs_affordable_attacker_20261120.png',ROOT/'docs/figures/pbs_affordable_followup_20261120.png',
        ROOT/'artifacts/pbs_own_d1_20261119/preserved_openings/manifest.json']
    files=sorted(set(p for p in files if p.exists()))
    report=dict(files=len(files),uncompressed_bytes=sum(p.stat().st_size for p in files),
        excluded='All policy weights, .pt state/belief files, opening banks and databases. Originals remain on VM.')
    if write:
        folder=ROOT/'artifacts/study_archives';folder.mkdir(exist_ok=True)
        manifest=folder/'affordable_attacker_20261120_manifest.json'
        entries=[]
        for p in files:
            entries.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        manifest.write_text(json.dumps(dict(report,entries=entries),indent=2)+'\n')
        archive=folder/'affordable_attacker_20261120.tar.gz'
        with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
            for p in files+[manifest]:tar.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
        with tarfile.open(archive,'r:gz') as tar:
            for entry in entries:
                assert hashlib.sha256(tar.extractfile(entry['path']).read()).hexdigest()==entry['sha256']
        report.update(archive=str(archive.relative_to(ROOT)),archive_bytes=archive.stat().st_size,
            sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),verified=True)
        (folder/'affordable_attacker_20261120_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');main(p.parse_args().write)
