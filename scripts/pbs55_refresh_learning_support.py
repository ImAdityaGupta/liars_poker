"""Scheduling and explicit state provenance for the refresh4 learning branch."""
from scripts.pbs_budget_precision import summarize_pools, merge_pools
from scripts.pbs_paired_statistics import paired_difference


def evaluation_record(rows, baseline, coefficients, round_number, label, seconds, targets):
    result = summarize_pools({4096:rows}, coefficients)['evaluations'][0]
    result.update(round=round_number, label=label, training_seconds=seconds,
                  cumulative_targets=targets, refresh=4,
                  metric='fixed-opponent head-to-head; not exploitability')
    reference = {r['seed']:r for r in baseline}
    paired_base = [reference[r['seed']] for r in rows]
    result['paired_vs_start'] = paired_difference(merge_pools(rows), merge_pools(paired_base), coefficients)
    result['paired_vs_start']['games_per_seat'] = result['games_per_seat']
    return result


def next_episodes(previous, collection_seconds, target_seconds=360):
    proposed = 32*max(4, round(previous*target_seconds/max(collection_seconds, 1)/32))
    return max(128, min(1536, max(previous//2, min(previous*2, proposed))))


def quick_due(training_seconds, completed):
    return next((index for index, minutes in enumerate((45, 90), 1)
                 if training_seconds >= minutes*60 and index not in completed), None)
