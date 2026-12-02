"""Finish the two explicitly approved frozen-reference panels, then become idle.

The laptop verifies/downloads the results before stopping the rental. This
worker never changes instance state or the source checkpoint.
"""
import fcntl
import json
import time
import traceback

from scripts.pbs_six_frontier_study import OUT, atomic
from scripts.queue_six_frontier_fit import run


def main():
    started = time.time()
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run('scripts.check_six_frontier_references', [], 'reference_policy_checks', 600)
        for panel in ('H152', '2x2_50'):
            run('scripts.exact_six_frontier', [
                'integrate', '--panel', panel, '--seconds', '60',
                '--max-ply', '6', '--prefix-tag', 'p6',
            ], f'{panel}_prefix', 900)
            run('scripts.exact_six_frontier', [
                'score', '--panel', panel, '--games', '32', '--prefix-tag', 'p6',
            ], f'{panel}_32', 7200)
        for panel in ('H152', '2x2_50'):
            run('scripts.exact_six_frontier', [
                'score', '--panel', panel, '--games', '128', '--prefix-tag', 'p6',
            ], f'{panel}_128', 14400)
        result = dict(stage='reference_matches_complete', seconds=time.time()-started,
                      games_per_seat=128, policies=['H152', '2x2_50'],
                      utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      next='Download and verify results, then stop research VM with disk retained')
        atomic(OUT / 'reference_matches_complete.json', result)
        atomic(OUT / 'queue.json', result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        failure = dict(stage='failed', task='reference_matches', traceback=traceback.format_exc())
        atomic(OUT / 'reference_matches_failed.json', failure)
        atomic(OUT / 'queue.json', failure)
        raise
