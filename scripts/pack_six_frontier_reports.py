"""Small report backup only: exclude policies, checkpoints, PBSs and tensors."""
import tarfile,hashlib,json
from scripts.pbs_six_frontier_study import OUT,atomic

def main():
    names=['collection.json','inputs.json','expanded_inputs.json','audit.json','labels_audit.json',
        'teacher_benchmark.json','teacher_calibration.json','reuse_check.json','inspection_reuse_check.json',
        'branch_check.json','branch_layout_check.json','reclaimed_2478.json','control_check.json',
        'conditional_check.json','export_check.json','branch_runtime.json','queue.json','status.json',
        'data_profile.json','matrix_selection.json','tensor_teacher_benchmark.json','tensor_teacher_audit.json',
        'support_profile.json','branch_gate.json','cache_audit.json','fixed_prefix_check.json','matrix_audit.json',
        'holdout/selection.json','holdout/result.json','holdout/preflight.json','holdout/secondary_comparison.json','holdout/audit.json',
        'frontier_distribution_change.json','refit_collection/collection.json','followup_supervisor.json','primary_queue_complete.json',
        'followup_failed.json','fit_generalization_diagnostics.json','game_control_pilot.json',
        'prefix_coverage.json','refit_test/selection.json','refit_test/result.json','refit_test/audit.json','interval_sensitivity.json','search_cost_audit.json',
        'final_checks_timeout.json','final_checks_failed.json','final_checks_skipped.json','teacher_check_failed.json',
        'reference_matches_complete.json','reference_matches_failed.json','reference_policy_checks.json']
    paths=[OUT/n for n in names if (OUT/n).exists()]
    paths += [OUT/'expanded/collection.json']
    for pattern in ('eval/*/*/result.json','eval/*/*/records/*.json',
                    'exact/*/*/p*/score.json','exact/*/*/p*/complete.json','exact/*/*/p*/records/*.json',
                    'fits/*/report.json','fits/*/curve_*.json','branches/*/complete.json',
                    'branches/*/initial.json','branches/*/start.json','branches/*/training.jsonl',
                    'branches/*/publication_*.json','branches/*/latest_policy.json','stronger_teacher/*.json',
                    'followup_queue_complete.json','teacher_check_timeout.json','teacher_check_skipped.json',
                    'concurrency_benchmark/*.json'):
        paths.extend(OUT.glob(pattern))
    archive=OUT/'reports.tar.gz'
    with tarfile.open(archive.with_suffix('.tmp'),'w:gz') as tar:
        for p in paths:
            if p.is_file():tar.add(p,arcname=str(p.relative_to(OUT)))
    archive.with_suffix('.tmp').replace(archive)
    receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(paths))
    atomic(OUT/'reports_receipt.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
