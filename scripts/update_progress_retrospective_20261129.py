"""Append an explicitly attributed retrospective without altering the old diary."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'progress_report.txt'
MARKER=b'BEGIN CODEX RETROSPECTIVE - 29 NOVEMBER 2026'
TEXT='''

======================================================================
BEGIN CODEX RETROSPECTIVE - 29 NOVEMBER 2026
======================================================================

Authorship: the following update was written by Codex at the user's request,
after reviewing the repository's experiment reports, source and saved results.
It is a retrospective summary, not an entry written in the user's own voice.
All earlier text above has been preserved byte-for-byte. Dated descriptions
of running machines in older entries are historical, not current status.

Coverage: roughly 15 October to 29 November 2026. The more detailed account,
with graphs and links to primary experiment records, is:
docs/explainers/showdown_rank6_5v5_research_journey.md

1) From neural CFR+ to useful large-game reference policies

The recipe developed earlier in this diary became a practical starting point:
unit regret records, larger traversal budgets, balanced training work, sensible
regret learning rates, and proper periodic O4 fitting of the average policy.
The late D8M recipe produced B for the six-rank, four-card-each 69-claim game,
with a restricted depth-one gap around 8.4%. This was a useful policy, not a
certificate that the large game was solved.

M-series experiments then optimized P1's first two decisions against a growing
menu of opponents, retaining B later. Q/R did the corresponding work for P2;
R explicitly included a second P2 decision. These methods improved early play,
but generating new continuation columns was the expensive part. Large speedups
came from batching and removing Python, redundant allocation and padded work.
Mu/rho repeated the approach with a stronger learned hybrid suffix S. Gains
eventually became small, and the selected policies/results were archived.

An important evaluation lesson: direct D1 could seriously understate weakness,
especially against P2. Q01 scored about 48.28% as P2 against direct D1 but only
41.79% against optimized early play followed by its own frozen D1. The attacker
had improved; the policy had not suddenly deteriorated. Optimized early play
and direct D1 must remain separate diagnostics.

2) A family of six-rank Showdown games

We added asymmetric hand sizes and trained the sixteen ordered allocations
with two to five cards per seat. Earlier 18/18e and 30-claim work supplied exact
small-game checks and useful recipes, but their scores do not fill these rows.
The 18e EXACT-action run and selected checkpoints were also preserved locally.

The practical larger-game baseline became fully trainable early tables plus
neural later play: first four public decisions tabular, then neural CFR+.
Only the neural average uses O4; early table averages are accumulated directly.
Rotating jobs used increasing intended edge budgets and periodic publication,
with batch tuning and resumable checkpoints. Some allocations reached small
restricted-D1 gaps quickly; larger ones plateaued higher. Meta refinement of
2v5 helped in some comparisons but was not a universal cheap replacement.

The fresh 5v5 hybrid supplied H074 and H152 (74k and 152k training updates).
H152's calibrated D1 gap was still roughly 4.9 percentage points. It became a
strong, inexpensive evaluation reference for the later search experiments.

3) Public-belief search and value learning

We explored ReBeL-inspired local CFR search with value networks, first in small
games and then at 30 claims, 4v4 and 5v5. Public beliefs contain the history and
both reach vectors, with deck compatibility handled explicitly. Search passes
these reaches down the tree; the network predicts hand values, not beliefs.

Deeper searches and stronger targets helped, but simply repeating more learning
rounds did not give reliable continuing improvement. Data coverage mattered:
extra query collection often missed important early frontiers, many labels
were correlated, and better saved-data RMSE did not guarantee a better policy.
The cost was dominated by search/label generation and evaluation, not fitting.
A011 remains a useful strong neural-search reference from this period.

Cheap analytic leaves were surprisingly competitive: immediate CALL, or a
half mixture of CALL and a best action assuming the opponent then calls.
One major correction changed the conclusions: a modified averaging update
was unstable around changes in the baseline's chosen action. Exact reweighting
of the explicit continuation policy improved measured P2 performance against
H152 from about 39.54% to 50.40%, without new learning. This was not evidence
that every earlier neural experiment had the same bug. Hidden search randomness,
reach-weighted averaging and commitment to the planned block also needed care.

4) Growing trees with explicit CALL-versus-continuation leaves

The strongest recent route is SoG-inspired growing search with a deterministic
average policy, carried reaches and a gadget at later solves. Its useful leaf
model is a small game: the actor can CALL for an exact payoff or CONTINUE using
a learned matrix M. The matrix is shared by latest claim, indexed by both hands,
and produces both players' values coherently under the current ranges.

M is learned indirectly from larger searches' per-hand value vectors. It is
an option beside CALL, not a universally accurate standalone continuation.
Projecting training parameters to the payoff range used during search fixed
a consequential fitting/deployment mismatch. Larger public trees then helped:
uniform four-ply openings plus selected extra branches gave strong candidates.
Optimized kernels made million-edge solves around 10-15x faster in measured
implementation probes. This made 3.12M-edge openings feasible on one 5090.

More local CFR updates improve the chosen surrogate game, but may not improve
whole-game play when continuation values are the bottleneck. Small exact tests
also showed that retaining regrets across growth while publishing a fresh
average works; old averages initially lag because they include weaker trees.

5) Current evidence and remaining uncertainty

The latest comparison is between a single-M reference G50 and 2x2_50, which
adds a small two-sided continuation game with four matrices. Richer leaves
fit targets better and the resulting policy beats H152 and A011 in the saved
fixed matchups. However, it has not clearly beaten G50: balanced win rate
50.050% [49.965%, 50.134%], at the 29 November 01:31 UTC snapshot.

We tightened evaluation using compatible-hand integration, exact opening
contributions and cheap rollout controls. Such intervals measure sampling
noise, not the strength of an attacker. Near-zero restricted-D1 gaps and wins
against one fixed opponent do not establish Nash equilibrium.

The opening tendency is now pair-heavy: G50 and 2x2_50 use about 73-74% pairs
and about 25-26% six-high. The older original-M large opening used about 67%
high cards. The big shift happened before the latest 2x2 model. This is not
simply bidding a private pair; both policies often open pairs without one.
An exact opening-action diagnostic found substantial unresolved suffix mass,
so we cannot yet infer a unique optimal human opening rule from these policies.

We are preserving playable G50 and 2x2_50 references, their matrices, source
and score provenance. The same G50 opening supports G0/G100 handoff variants.
Preserving these does not imply keeping resumable CFR training buffers. The
immediate research boundary is to retain these references and understand the
opening evidence before agreeing a larger game. No eight-rank run was started
as part of this update.

Interpretation: there is real progress beyond the hybrid in fixed matches,
and several strong structural lessons. We still lack a cheap, reliably strong
attacker across all search architectures and a proven route from unlimited
extra compute to indefinitely better play. Those remain research questions.

END CODEX RETROSPECTIVE - 29 NOVEMBER 2026
======================================================================
'''

if __name__=='__main__':
    old=PATH.read_bytes()
    if MARKER in old:raise SystemExit('Retrospective already appended; original text left untouched.')
    new=old+TEXT.replace('\n','\r\n').encode('utf-8')
    PATH.write_bytes(new)
    check=PATH.read_bytes()
    assert check[:len(old)]==old and check.count(MARKER)==1
    receipt=dict(original_bytes=len(old),original_sha256=hashlib.sha256(old).hexdigest(),
                 preserved_prefix_sha256=hashlib.sha256(check[:len(old)]).hexdigest(),
                 added_bytes=len(check)-len(old),authorship='Codex retrospective; previous text unchanged')
    (ROOT/'docs/data/progress_report_append_20261129.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))
