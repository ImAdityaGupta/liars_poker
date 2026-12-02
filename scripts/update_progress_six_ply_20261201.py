"""Append the attributed six-ply review, preserving every earlier diary byte."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'progress_report.txt'
DATA = ROOT / 'docs/data'
REPORTS = ROOT / 'artifacts/pbs_six_frontier_20261201/reports'
MARKER = b'BEGIN CODEX UPDATE - 1 DECEMBER 2026: SIX-PLY REVIEW'

TEXT = '''

======================================================================
BEGIN CODEX UPDATE - 1 DECEMBER 2026: SIX-PLY REVIEW
======================================================================

Authorship: this update was written by Codex at the user's request. All
earlier diary text, including the 29 November retrospective, is preserved
byte-for-byte. This summarizes completed experiments and a recommendation;
it does not change or stop the production run.

We built uniform six-ply search plus 10M selected edges on one RTX 5090:
164.6M public edges, about 53 times the 3.12M opening of 2x2_50. Partitioned
execution and compact storage made it feasible. Production now uses a fixed
tree and frozen 2x2 continuation game; additional updates improve the solve
of that model rather than generating new data or extending the tree.

An important engineering correction was needed: the first storage design
could resume regrets but could not cheaply supply the complete historical
average for play. We preserved regrets, restarted averaging after update
2262, and now store directly playable reach-weighted averages at every depth.
Future designs need recovery and policy deployment to work from the outset.

The tested source2580 snapshot has 318 updates in that restarted average.
Its balanced win rates (95% intervals) are:
  versus H152:    51.368% [51.048%, 51.688%]
  versus 2x2_50:  50.077% [49.925%, 50.228%]
It beats the hybrid but has not demonstrated a gain over the smaller search
reference. This is not an equal-convergence comparison, and a direct-match
tie does not establish equal exploitability. Own D1 and min-raise-twice-D1
also fail to give the attacker a balanced advantage; they do not certify
equilibrium. Exact opening integration and controls made the intervals
useful with only 128 sampled residual public paths per seat in each match.

About 91.56% of collected source self-play games end inside the opening.
That does not remove leaf-model dependence: alternative actions and rarely
played continuations still affect early CFR decisions. Adversarial play
can also reach the frontier much more often than self-play.

We collected actual frontier beliefs, generated 6411 local-search labels,
and refitted the continuation matrices. Selected-fit error fell 13.9% on
validation, 7.7% on independent unseen histories, and 5.3% on new-policy
frontiers. Same-claim augmentation did not clearly beat originals-only
fitting. A separate +200-update branch scored 50.068% [49.944%, 50.191%]
against the source: prediction improved, but playing strength did not
demonstrably improve. Most new-frontier prediction gain was in the other
player's head, rather than the acting player's. Production retains old M.

Opening behavior remains sensitive to the model. The later original-M
average opens about 90% pairs and 10% high cards, mostly six-high. Refitting
raised high-card openings without a demonstrated strength gain. Pair-heavy
play is a useful tendency, but we still cannot give a unique Nash opening
rule or treat opening frequency itself as a strength metric.

At 18:21 UTC production was running at 4665/8192, about 27.5 seconds/update,
with 2403 updates in the new average and 632 GiB free. Reaching 8192 would
take roughly another 27 hours before checkpoint overhead. The completed
reference matches do not evaluate this later average.

Recommendation: make one bounded comparison of a later saved six-ply policy
against 2x2_50 and the min-raise-twice stress test, preserve the result, then
move research to the agreed larger game. We need not wait for 8192 to make
that decision. Six-ply was a useful engineering and research test, but has
not yet earned its extra cost as a default recipe. Carry forward explicit
CALL/continuation games, coherent averages, commitment to the frontier,
selective expansion and efficient scoring. Do not declare 5v5 solved.

The stopped research VM still holds the large source and refit policies.
Its data, matrices, code and scores are backed up on the laptop, but that
small backup does not contain the large six-ply policies. Production remains
running unchanged; no larger-game training or new evaluations were launched.

Detailed explanation, graphs and experiment links:
docs/explainers/showdown_rank6_5v5_research_journey.md (sections 10-11)
docs/experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md

END CODEX UPDATE - 1 DECEMBER 2026: SIX-PLY REVIEW
======================================================================
'''


def main():
    old = PATH.read_bytes()
    if MARKER in old:
        raise SystemExit('Update already appended; earlier text left untouched.')

    evidence = {
        'authorship': 'Codex retrospective, 1 December 2026',
        'production_read_only_utc': '2026-12-01T18:21:24Z',
        'production': {
            'update': 4665, 'target': 8192, 'average_start': 2262,
            'averaged_updates': 2403, 'seconds_per_update': 27.5113449501805,
            'average_storage_gib': 55.07727336883545,
            'disk_free_gib': 631.7674407958984,
            'average_opening_percent': {
                'RankHigh': 10.048572928297336, 'Pair': 89.8047767849563,
                'High6': 9.467544629066833,
            },
        },
        'edges': {'six_ply': 164617244, '2x2_50': 3121387},
        'panels': {},
    }
    for model, opponent in [('p6', 'H152'), ('p6', '2x2_50'),
                            ('p6', 'N0'), ('p6', 'N2'),
                            ('refit200', 'source2580')]:
        seats = []
        for seat in (0, 1):
            path = REPORTS / f'exact/{model}/{opponent}/p{seat}/score.json'
            raw = path.read_bytes()
            row = json.loads(raw)
            seats.append({
                'seat': seat, 'win_percent': row['win_percent'],
                'ci95': row['ci95'], 'n': row['n'],
                'source': path.relative_to(ROOT).as_posix(),
                'sha256': hashlib.sha256(raw).hexdigest(),
            })
        mean = sum(row['win_percent'] for row in seats) / 2
        half = math.hypot(*[(row['ci95'][1] - row['ci95'][0]) / 2
                             for row in seats]) / 2
        evidence['panels'][f'{model}/{opponent}'] = {
            'seats': seats, 'balanced_win_percent': mean,
            'balanced_ci95': [mean - half, mean + half],
        }
    DATA.mkdir(exist_ok=True)
    (DATA / 'showdown55_six_ply_review_20261201.json').write_text(
        json.dumps(evidence, indent=2) + '\n', encoding='utf-8')

    addition = TEXT.replace('\n', '\r\n').encode('utf-8')
    with PATH.open('ab') as target:
        target.write(addition)
    check = PATH.read_bytes()
    assert check[:len(old)] == old and check.count(MARKER) == 1
    receipt = {
        'original_bytes': len(old),
        'original_sha256': hashlib.sha256(old).hexdigest(),
        'preserved_prefix_sha256': hashlib.sha256(check[:len(old)]).hexdigest(),
        'added_bytes': len(addition),
        'authorship': 'Codex update; all previous diary bytes preserved',
    }
    (DATA / 'progress_report_append_20261201.json').write_text(
        json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
