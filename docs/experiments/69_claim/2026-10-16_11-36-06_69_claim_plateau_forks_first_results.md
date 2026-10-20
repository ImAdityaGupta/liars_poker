# 69 claims: plateau forks — larger updates break the 0.13 plateau and keep improving in steps

**Status:** results, 17 October 2026. First written from the evaluator VM's
10:32 UTC scores on 16 October; this version uses the **17 October, 12:07
UTC** scores. C, F, M and DL stopped at 3B extra edges, and L and LF at 2B.
D, D24 and D10 stopped at 11B. Overnight, Codex's queue cycled three arms:
D2M (to 30B), D4M (to 33B) and D8M, a new arm with 8M edges per update forked
from D4M at 18B (to 32.6B). The figures use the later 18 October 10:56 UTC
scores, when D8M had reached 78B extra edges. The overnight analysis and
next steps are in [the overnight floor](2026-10-18_12-03-58_69_claim_overnight_floor_diagnosis.md). Design, arms and launch details:
[averaging weights and the late-training plateau, Experiment
2](2026-10-16_00-44-33_69_claim_average_weights_and_plateau.md#experiment-2-late-stage-update-allocation-and-learning-rate)
(Codex).

**D4M source correction:** D4M resumes D2M's iteration-36,500 checkpoint (10B
extra edges, 16B total). The 21:30 UTC version of this note reported an
earlier D4M start from iteration 35,000. Codex archived that run and its
evaluator outputs, and nothing below uses them.

**In brief:**
- **D breaks the 0.13 plateau.** It uses 1M sampled edges per iteration with
  120 regret steps, against the control's 200k with 24. Its score fell from
  0.131 at the fork to **0.115** after 3B extra edges. Paired on the same
  games, D at 3B beats C at 3B by **0.0134 [0.0110, 0.0157]**.
- **Update size ranks the first arms; the learning rate and extra fitting do
  not.**
  - At 3B: D 0.115, M (500k) 0.121, C (200k) 0.127.
  - Dropping D's LR to 1e-4 (DL) changes nothing: +0.0010 [−0.0009, +0.0030].
  - Among the 200k arms, doubling the steps (F), lowering the LR (L) or both
    (LF) are all within ±0.0015 of C, with intervals that include zero.
- **The levels called floors at 02:40 UTC were flat steps.** Overnight, D2M
  fell from 0.100 to **0.094** (window means), after a flat stretch of 7B.
  D4M fell from 0.0975 to **0.092**. D4M at 33B scores 0.091: 0.040 [0.037,
  0.043] below the A2 fork point. See [section 7](#7-overnight-the-levels-break-again).
- **8M edges per update matches 4M per edge, and costs less.** Over 14B of
  matched edges, D8M and D4M never differ by more than 0.001. D8M takes 6.3
  training minutes per 1B edges, against D4M's 7.9 and D2M's 11.1.
- **Larger updates are close to done paying off in cost.** Traversal now
  takes 4.1 minutes per 1B at every update size, two thirds of D8M's
  training time.
- **A third of the wall clock is not training.** Overnight, 1B edges took 11.9
  wall-clock minutes. Of those, 8.4 were training, 2.15 O4 snapshots, and 1.3
  checkpoints and switching between arms.
- **The published average lags far behind.** The last 1B edges hold only 3%
  of D4M's O4 average, and half its weight is more than 17B edges old.
- **At 1M edges, a higher LR helps and less fitting changes nothing.** D10
  (LR 1e-3) is 0.0047 [0.0035, 0.0059] below D at 11B. D24, with a fifth of
  D's regret steps, is level with D at 44% of the training time.
- **Against J, D4M at 33B wins 53.41%** [53.37, 53.46], the best so far. That
  is up 0.07 [0.01, 0.14] on D4M at 17B, so the overnight depth-one drop is
  real. The depth-one ranking holds against J for all eight policies played.
  See [section 4](#4-against-j).

![Plateau forks: score by total sampled edges (log scale) and by extra training time, and win rate against J](../../figures/cfr69_plateau_forks.png)

The same scores with only the main line, each arm smoothed over five
snapshots, and the two newest forks from D8M (see
[the follow-up](#follow-up-wider-expansion-versus-more-regret-fitting)):

![Main line from the A2 fork through D, D2M, D4M and D8M by total edges, with J results; D8M and its forks (W16, F480, L6, S8X2 and the 24M-edge K24 forks) by edges and by training time](../../figures/cfr69_plateau_main_line.png)

## 1. What ran

All seven first-generation arms resume `A2_L3_FORK` at iteration 30,000:
unit regret weights, full/8/8, recursive Q256 and O4 averaging. Each keeps
its optimizer state, cumulative regrets and historical strategy data. Every
arm refits Q every 100M intended edges.

| Arm | Edges per iteration | Regret LR | Regret steps | Online strategy steps | Training minutes per 1B edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| C: unchanged control | 200k | 3e-4 | 24 | 6 | 22.3 |
| F: more fitting | 200k | 3e-4 | 48 | 6 | 31.3 |
| L: lower LR | 200k | 1e-4 | 24 | 6 | 21.4 |
| LF: lower LR, more fitting | 200k | 1e-4 | 48 | 6 | 31.3 |
| M: medium updates | 500k | 3e-4 | 60 | 15 | 18.3 |
| D: large updates | 1M | 3e-4 | 120 | 30 | 18.2 |
| DL: large updates, lower LR | 1M | 1e-4 | 120 | 30 | 18.4 |

C, M and D do the same fitting per edge: 120 regret steps per 1M edges.
D makes one policy update where C makes five, each with five times the data.
The second forks of D are described in section 5.

## 2. Depth-one scores

Depth-one CALL scores from the evaluator; lower is better. Each row has
68–83k games per seat and about ±0.004 of scoring error. The evaluator scores
the source run's iteration-30,000 policy at 0.131. That is about 0.001 above
the trainer's own scorer, so compare within this table, not with older
tables. D's continuation beyond 3B is in section 5.

| Extra edges | C | F | L | LF | M | DL | D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (fork) | 0.131 | 0.131 | 0.131 | 0.131 | 0.131 | 0.131 | 0.131 |
| 0.5B | 0.130 | 0.131 | 0.128 | 0.129 | 0.128 | 0.129 | 0.129 |
| 1.0B | 0.130 | 0.128 | 0.127 | 0.127 | 0.128 | 0.125 | 0.127 |
| 1.5B | 0.128 | 0.127 | 0.126 | 0.127 | 0.124 | 0.124 | 0.122 |
| 2.0B | 0.126 | 0.127 | 0.124 | 0.125 | 0.123 | 0.121 | 0.119 |
| 2.5B | 0.124 | 0.127 | | | 0.123 | 0.117 | 0.116 |
| 3.0B | 0.127 | 0.126 | | | 0.121 | 0.115 | **0.115** |

**Paired differences.** Each pair is scored on the same seed-417 game indices,
so most game-to-game noise cancels. Negative means the first policy is better.

| Comparison | Games per seat | Difference [95% interval] |
| --- | ---: | ---: |
| D at 3B − C at 3B | 68,600 | **−0.0134** [−0.0157, −0.0110] |
| D at 3B − F at 3B | 68,600 | −0.0119 [−0.0144, −0.0094] |
| D at 3B − fork point | 87,400 | −0.0163 [−0.0185, −0.0141] |
| D at 2B − C at 2B | 72,000 | −0.0064 [−0.0085, −0.0043] |
| M at 3B − D at 3B | 74,080 | +0.0065 [+0.0044, +0.0086] |
| M at 3B − C at 3B | 68,600 | −0.0068 [−0.0090, −0.0046] |
| M at 2B − D at 2B | 73,400 | +0.0037 [+0.0018, +0.0057] |
| DL at 3B − D at 3B | 74,200 | +0.0010 [−0.0009, +0.0030] |
| DL at 2B − D at 2B | 73,400 | +0.0019 [−0.0000, +0.0037] |
| F at 3B − C at 3B | 68,600 | −0.0015 [−0.0037, +0.0007] |
| F at 2B − C at 2B | 68,600 | +0.0014 [−0.0006, +0.0033] |
| L at 2B − C at 2B | 68,600 | −0.0011 [−0.0031, +0.0009] |
| LF at 2B − C at 2B | 68,600 | −0.0003 [−0.0022, +0.0016] |
| C at 2.5B − fork point | 68,600 | −0.0058 [−0.0082, −0.0034] |
| C at 3B − fork point | 68,600 | −0.0029 [−0.0053, −0.0005] |

The intervals treat games as independent and were not corrected for the
number of comparisons. The D results are far outside that concern. The
small ones are not.

## 3. Reading the results

- **This points to noise in each policy update.** With 200k edges, each
  iteration's regret targets come from a small sample of the tree. The
  network fits them, and the next policy moves partly on that noise.
  Five times the data per update, with the same fitting per edge, gives
  better-estimated updates. The improvement ranks by update size: M is
  between C and D at every snapshot from 1.5B. In the
  [A2 extension note](2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md#7-update-16-october-the-lr-drop-fork-does-not-break-the-plateau)
  this was one of four candidate limits, and the only one not ruled out by
  then. Section 5 shows the same pattern again from D at 3B, with 2M edges.
- **A smaller step is not a substitute.** Lowering the LR also reduces how
  far each update moves, but L, LF and DL did nothing measurable. A smaller
  step still follows the same noisy direction; more data changes the
  direction.
- **More fixed-LR fitting did not improve this comparison.** F and LF double
  the regret steps and match C. This weakens the hypothesis that insufficient
  step count explains the 200k-edge plateau. It does not establish that the
  targets were fitted optimally or that better optimization cannot help.
- **Averaging works against D, if anything.** With linear averaging, C's
  15,000 post-fork iterations carry more weight in the average than D's 3,000.
  Each D iteration has five times the strategy rows at a similar weight per
  row, so the totals may be closer than that suggests (see the
  root-normalisation audit in the design note). Either way, D's average is at
  least as anchored to the pre-fork policies as C's. Its lead is not an
  averaging artefact.

**Caveats:**
- One seed, one fork point.
- D also gets 30 online strategy steps per iteration. That matches C per
  edge, but each block of steps is larger.
- Depth-one scores measure exploitability by one responder; the J games in
  section 4 are a separate check.

## 4. Against J

J is the June production policy (overnight run, 240-minute snapshot). Each
policy played J with `scripts/play_policies_head_to_head.py --reps 200`
(12 threads; D2M, D4M and D8M with 4). Every hand pair is played with its exact deal
weight, in both seats, with calls averaged exactly: 5.7M games per row. The
local copies were checksum-verified against the evaluator.

| Policy | Edges | Depth-one score | Win rate against J | 95% interval | As first player | As second player |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| A2, 20,000 iterations (previous best) | 4B | 0.136 | 52.32% | 52.28–52.37% | 52.02% | 52.63% |
| C, 45,000: unchanged control | 6B + 3B | 0.127 | 52.78% | 52.74–52.82% | 52.54% | 53.02% |
| D, 33,000: 1M edges, 120 steps | 6B + 3B | 0.115 | 52.95% | 52.91–53.00% | 52.71% | 53.19% |
| D24, 36,000: 1M edges, 24 steps | 6B + 6B | 0.108 | 53.09% | 53.05–53.13% | 52.86% | 53.32% |
| D2M, 34,500: 2M edges, 120 steps | 6B + 6B | 0.107 | 53.14% | 53.10–53.18% | 52.92% | 53.36% |
| D2M, 36,500: 2M edges, 120 steps | 6B + 10B | 0.100 | 53.26% | 53.22–53.30% | 53.06% | 53.47% |
| D4M, 38,250: 4M edges, 120 steps | 6B + 17B | 0.098 | 53.34% | 53.29–53.39% | 53.15% | 53.54% |
| D4M, 42,250: 4M edges, 120 steps | 6B + 33B | 0.091 | 53.41% | 53.37–53.46% | 53.27% | 53.55% |
| D8M, 42,752: 8M edges, 120 steps (best depth-one snapshot) | 6B + 52B | 0.084 | **53.43%** | 53.39–53.47% | 53.39% | 53.48% |

- **D8M at 52B, its best depth-one snapshot, barely beats D4M at 33B:**
  53.43% against 53.41%, +0.02 [−0.04, +0.08] (independent matches). Its
  depth-one lead over D4M at 33B is 0.0073 [0.0059, 0.0086], which the
  earlier rate (0.01 of depth-one per 0.1 points) would turn into about
  +0.07. It gained as first player (+0.12) and lost a little as second
  (−0.08). It was chosen as the lowest of about nine neighbouring snapshots,
  so part of its depth-one lead is selection luck. See
  [the overnight floor](2026-10-18_12-03-58_69_claim_overnight_floor_diagnosis.md).
- **D4M at 33B** was 1.09 points above
  A2, and 0.07 [0.01, 0.14] above D4M at 17B (treating the two matches as
  independent). The gain is small but its interval excludes zero, and it is
  larger as first player (+0.12) than as second (+0.01).
- **D4M at 17B** was ahead in both seats:
  1.02 points above A2's previous best. It is 0.08 [0.02, 0.14] above D2M at
  10B, its fork point; that interval treats the two matches as independent.
  The two intervals touch, so the gain against J is small but real. The
  depth-one gain was 0.0025, a third of D2M's from 6B to 10B, and the J gain
  is about two thirds of D2M's 0.12.
- **D2M at 10B** was 0.94 points above A2, 0.31 above D at 3B, and 0.12 above
  D2M's own 6B snapshot, with intervals that do not overlap.
- **D2M and D24 at 6B are close.** D2M's lead over D24 is 0.05 points, and
  the intervals overlap. Their depth-one scores at that point were also level
  (+0.0003 [−0.0011, +0.0017]).
- **The two measures agree on the order.** Every policy that scores lower on
  depth-one also wins more against J, though D8M's gain over D4M at 33B is
  within noise. The control gained more against J (+0.46
  over A2) than its depth-one score suggests, which repeats what happened on
  the A2 extension.
- **The intervals cover only claim sampling** with these fixed policies.
  They say nothing about seeds or other opponents.

## 5. D continued, and its second forks

Codex's follow-up queue (`scripts/run_cfr69_plateau_followup.sh`) forked D's
iteration-33,000 checkpoint (3B extra, 9B total) three ways and cycled them
with D in 1B blocks, to 11B. An earlier D24 and D10 start from the wrong
checkpoint was quarantined and is not used here. D4M joined later, forked
from D2M's iteration-36,500 checkpoint (10B extra, 16B total). D, D24 and D10
are paused at 11B with their checkpoints kept. This section covers the scores
up to 02:40 UTC; section 7 continues D2M and D4M overnight and adds D8M.

| Arm | Resumes | Edges per iteration | Regret steps | Regret steps per 1M edges | Strategy steps | Regret LR | Training minutes per 1B edges |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D, continued | — | 1M | 120 | 120 | 30 | 3e-4 | 18.3 |
| D24: less fitting | D at 3B | 1M | 24 | 24 | 6 | 3e-4 | 8.0 |
| D10: higher LR | D at 3B | 1M | 120 | 120 | 30 | 1e-3 | 18.2 |
| D2M: larger update | D at 3B | 2M | 120 | 60 | 30 | 3e-4 | 11.1 |
| D4M: larger again | D2M at 10B | 4M | 120 | 30 | 30 | 3e-4 | **7.9** |

Depth-one scores by extra edges since the A2 fork. Rows from 5B have
120–565k games per seat, so their scoring error is ±0.001–0.002:

| Extra edges | D | D24 | D10 | D2M | D4M |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.0B (D's fork) | 0.115 | 0.115 | 0.115 | 0.115 | |
| 3.5B | 0.114 | 0.113 | 0.115 | 0.114 | |
| 4.0B | 0.113 | 0.113 | 0.113 | 0.112 | |
| 4.5B | 0.114 | 0.113 | 0.112 | 0.112 | |
| 5.0B | 0.114 | 0.111 | 0.111 | 0.112 | |
| 5.5B | 0.111 | 0.112 | 0.111 | 0.109 | |
| 6.0B | 0.112 | 0.108 | 0.109 | 0.107 | |
| 6.5B | 0.110 | 0.108 | 0.109 | 0.106 | |
| 7.0B | 0.110 | 0.109 | 0.107 | 0.106 | |
| 7.5B | 0.110 | 0.105 | 0.106 | 0.103 | |
| 8.0B | 0.108 | 0.107 | 0.106 | 0.104 | |
| 8.5B | 0.107 | 0.107 | 0.105 | 0.103 | |
| 9.0B | 0.106 | 0.107 | 0.104 | 0.102 | |
| 9.5B | 0.107 | 0.107 | 0.103 | 0.102 | |
| 10.0B (D4M's fork) | 0.107 | 0.106 | 0.103 | 0.101 | 0.101 |
| 10.5B | 0.106 | 0.106 | 0.104 | 0.101 | 0.102 |
| 11.0B | 0.107 | 0.107 | 0.101 | 0.099 | 0.101 |
| 11.5B | | | | 0.101 | 0.100 |
| 12.0B | | | | 0.101 | 0.100 |
| 12.5B | | | | 0.101 | 0.099 |
| 13.0B | | | | 0.099 | 0.099 |
| 13.5B | | | | 0.103 | 0.098 |
| 14.0B | | | | 0.099 | 0.097 |
| 14.5B | | | | 0.099 | 0.098 |
| 15.0B | | | | 0.100 | 0.098 |
| 15.5B | | | | | 0.098 |
| 16.0B | | | | | **0.096** |
| 16.5B | | | | | 0.098 |
| 17.0B | | | | | 0.098 |

Scores move slightly as games are added, so a few earlier entries differ by
0.001 from the previous version of this note.

| Comparison | Games per seat | Difference [95% interval] |
| --- | ---: | ---: |
| D4M at 17B − D2M at 15B (latest of each) | 283,000 | **−0.0029** [−0.0041, −0.0018] |
| D4M at 15B − D2M at 15B | 284,000 | −0.0030 [−0.0041, −0.0019] |
| D4M at 14B − D2M at 14B | 265,000 | −0.0017 [−0.0028, −0.0006] |
| D4M at 13B − D2M at 13B | 328,000 | +0.0004 [−0.0006, +0.0014] |
| D4M at 11B − D2M at 11B | 373,000 | +0.0015 [+0.0008, +0.0022] |
| D4M at 17B − D2M at 10B (D4M's fork) | 283,000 | −0.0025 [−0.0037, −0.0012] |
| D2M at 11B − D at 11B | 279,000 | −0.0075 [−0.0088, −0.0063] |
| D10 at 11B − D2M at 11B | 531,000 | +0.0025 [+0.0015, +0.0034] |
| D10 at 11B − D at 11B | 279,000 | −0.0047 [−0.0059, −0.0035] |
| D10 at 11B − D24 at 11B | 374,000 | −0.0048 [−0.0060, −0.0036] |
| D24 at 11B − D at 11B | 279,000 | −0.0001 [−0.0014, +0.0013] |
| D4M at 17B − D at 3B | 94,200 | −0.0165 [−0.0192, −0.0138] |
| D2M at 15B − D at 3B | 94,200 | −0.0143 [−0.0169, −0.0118] |
| D10 at 11B − D at 3B | 94,200 | −0.0117 [−0.0140, −0.0095] |
| D24 at 11B − D at 3B | 94,200 | −0.0077 [−0.0102, −0.0053] |
| D at 11B − D at 3B | 94,200 | −0.0074 [−0.0097, −0.0052] |

**D4M against D2M at every matched snapshot** (Codex,
`scripts/summarize_cfr69_d4m_vs_d2m.py`, run shortly before the 02:40 UTC
scores; negative means D4M is lower):

| Extra edges | Total edges | D4M | D2M | D4M − D2M [95% interval] |
| ---: | ---: | ---: | ---: | ---: |
| 11B | 17B | 0.1011 | 0.0992 | +0.0015 [+0.0008, +0.0022] |
| 12.5B | 18.5B | 0.0986 | 0.1006 | −0.0020 [−0.0029, −0.0010] |
| 13B | 19B | 0.0993 | 0.0990 | +0.0004 [−0.0006, +0.0013] |
| 13.5B | 19.5B | 0.0978 | 0.1029 | −0.0045 [−0.0056, −0.0033] |
| 14B | 20B | 0.0972 | 0.0989 | −0.0017 [−0.0028, −0.0006] |
| 14.5B | 20.5B | 0.0978 | 0.0994 | −0.0016 [−0.0026, −0.0006] |
| 15B | 21B | 0.0978 | 0.1005 | −0.0031 [−0.0042, −0.0020] |

Reproduce it on the evaluator VM with
`python scripts/summarize_cfr69_d4m_vs_d2m.py artifacts/cfr69_lr_screen_eval/depth1_call`.

Score at about 130 training minutes after D at 3B, the most every arm except
D24 has had:

| Arm | Snapshot | Training minutes since D at 3B | Score |
| --- | --- | ---: | ---: |
| D4M | 17B | 133 | **0.098** |
| D2M | 15B | 133 | 0.100 |
| D10 | 10B | 128 | 0.103 |
| D | 10B | 128 | 0.107 |
| D24 | 11B (latest) | 64 | 0.107 |

- **D4M takes over from D2M.** It was behind for its first 1B (+0.0015 at
  11B), level at 12–13B, and ahead from 14B: −0.0030 at 15B. It is also the
  best per training minute.
- **D2M stays well ahead of D**, by 0.0075 at 11B. Update size is still the
  largest lever.
- **At 1M edges the LR now separates the arms.** D10 at 1e-3 is 0.0047 below
  D and 0.0048 below D24 at 11B. Earlier LR changes did nothing: at 200k (L,
  LF), and at 1M from the A2 fork (DL at 1e-4).
- **D24's lead over D has gone.** It led by 0.0019 at 10B and is level at
  11B, after both flattened near 0.1065. Less fitting per edge still costs
  nothing, and D24 got there in 44% of D's time. So the number of regret
  steps does not set the level; the update size and the LR do.

**Caveats:** one seed per recipe, all from one checkpoint. The paired
intervals cover scoring noise only, not training randomness or the
randomness of each O4 fit (see section 6 for how large that is).

## 6. Has it levelled off?

**Written at 02:40 UTC; section 7 overturns its main reading.** The levels
below were flat steps, and D8M did not settle below D4M.

**Compare windows, not single snapshots.** Snapshots jitter more than
scoring noise explains. D2M's 11 snapshots from 10B to 15B have a standard
deviation of 0.0012 around their mean. Paired scoring noise between
neighbouring snapshots is about 0.0005. So each O4 refit, and the policy's
own wobble, adds roughly ±0.001. D2M at 13.5B, for example, scored 0.103
between two 0.099s. The table compares the per-game mean over a window of
snapshots with the window before it, on the same games:

| Arm | Latest window | Level | Change from the previous window [95% interval] | Previous window |
| --- | --- | ---: | ---: | --- |
| D | 9.5–11B, 4 snapshots | 0.1067 | −0.0001 [−0.0007, +0.0006] | 8–9B |
| D24 | 9.5–11B, 4 | 0.1064 | +0.0002 [−0.0006, +0.0009] | 7.5–9B |
| D10 | 9.5–11B, 4 | 0.1030 | **−0.0015** [−0.0022, −0.0009] | 8–9B |
| D2M | 12.5–15B, 6 | 0.1002 | −0.0004 [−0.0011, +0.0003] | 10–12B |
| D2M | 10–12B, 5 | 0.1005 | **−0.0022** [−0.0029, −0.0014] | 7.5–9.5B |
| D4M | 14.5–17B, 6 | **0.0975** | **−0.0011** [−0.0018, −0.0004] | 12–14B |

- **D, D24 and D2M have flattened; D4M and D10 have not.**
  - D and D24 have sat near 0.1065 for 2.5–3.5B.
  - D2M has sat near 0.100 since 10B. Over its last 2.75B it gained at most
    0.0011 (the interval's end), against 0.0022 in the window before.
  - D4M is still falling, at about 0.0008 per 1B, and D10 at about 0.001.
- **The levels are ordered by update size.** At 1M edges D sits at 0.1065, at
  2M D2M sits at 0.100, and at 4M D4M is at 0.0975 and still falling. Each
  doubling has bought a lower level, after a few billion edges spent level
  with its parent.
- **This looks like a noise floor.** Each update size improves until the
  noise in its updates balances the signal, and larger updates carry less
  noise. Stochastic optimisation with a fixed step behaves this way. If the
  reading is right, 8M-edge updates should level off lower again, and cost
  less per edge.
- **The LR result does not fit this reading.** In this picture a larger step
  should raise the floor, yet D10 at 1e-3 sits below D. A larger step may
  instead help the regret network follow the small changes in cumulative
  regret late in training.
- **D2M's floor is not yet certain.**
  - The 3B rule for calling a plateau came from 1M-edge arms, where the flat
    steps lasted 1.5–2B, that is 1,500–2,000 updates.
  - D2M's 5B is 2,500 updates. Counted in updates rather than edges, it is
    only somewhat longer than the false plateaus before it.
  - D and D24, at about 3,000 flat updates, are closer to that bar.

**The averaging now moves slowly.** The O4 strategy reservoir is a uniform
sample of every strategy row since iteration 1. Each row is weighted by its
iteration number t, times an inverse path probability, so iteration t counts
about t × its roots. Since the forks, t has only risen from 30,000 to
38,000–41,000 while the edges have tripled. The weights are therefore nearly
flat in edges, and the published policy is close to a plain average over the
whole run. Shares of the average's weight, computed from the trainer's root
counts along each arm's lineage:

| Snapshot | From before the A2 fork | From the last 1B edges | Edges back that hold half the weight |
| --- | ---: | ---: | ---: |
| D at 3B (D's fork) | 51% | 16.5% | 3.1B |
| D at 11B | 21% | 8.1% | 6.6B |
| D2M at 11B | 22% | 7.4% | 7.0B |
| D2M at 15B | 17% | 5.9% | 8.8B |
| D4M at 17B | 15% | 5.2% | 9.8B |

- **Each new 1B now moves the published policy about a third as much as it
  did at D's fork.** Any improvement in the policies therefore shows up
  slowly, and more slowly the longer a run goes. Weighting by t² instead of t
  would barely help (7% from D2M's last 1B), because t hardly changes over
  these runs.
- **It cannot explain the differences between arms.** At matched edges every
  arm carries the same share of old history: 21–22% from before the A2 fork
  at 11B. The lower levels of D2M and D4M must come from their policies.
- **It could hide real gains.** Suppose the policies from D2M's last 2.75B
  (about 16% of its average) were better than the average by some margin. A
  convex score would then have fallen by at least 16% of that margin.
  - The interval allows a fall of at most 0.0011, which puts the margin at
    no more than about 0.007.
  - Exact exploitability is convex; the depth-one score only roughly so.
  - That bound is loose: it is larger than the gaps between arms. So the
    averaging could be hiding a few thousandths, and it should be tested
    (section 7).

**The regret-fit logs show no abrupt change when the curves flattened.**
The following earlier summary averaged two metrics over each whole run:

| Run | Movement magnitude ÷ old-to-target gap | Residual error after the update ÷ before |
| --- | ---: | ---: |
| A2, LR 1e-3 (fast early stretch) | 0.52–0.56 | 0.94 |
| A2_L3_FORK and C, LR 3e-4 | 0.40–0.42 | 0.94–0.95 |
| D | 0.43–0.45 | 0.96–0.97 |
| D24 | 0.33 | 1.01 |
| D10 | 0.62–0.64 | 1.00–1.05 |
| D2M | 0.41 | 1.00 |
| D4M | 0.40 | 1.04 |

- The error is measured on each iteration's own information sets, against
  their aggregated targets.
- The movement column measures absolute movement, not the share of the gap
  actually closed. The residual column is the relevant measure of net L1
  improvement on the same update's visited information sets.
- Even in the fast stretch, the residual has stayed close to the initial gap.
  These whole-run numbers alone do not locate a fitting breakdown.
- They separate D10 (larger moves) from D24 (smaller moves), but D24 and D
  end at the same level. How far the regret network moves per update
  therefore does not by itself set the level.

## 7. Overnight: the levels break again

Scores from the evaluator at 17 October, 12:07 UTC. Between 03:53 and 12:07
UTC, Codex's queue cycled D8M, D4M and D2M in 1B blocks, with one O4 snapshot
per 1B.

| Arm | Resumes | Edges per iteration | Regret steps | Training minutes per 1B edges | Of which traversal | Regret fitting | Strategy fitting |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D | — | 1M | 120 | 18.1 | 4.7 | 10.2 | 3.2 |
| D2M | D at 3B | 2M | 120 | 10.7 | 4.2 | 5.1 | 1.4 |
| D4M | D2M at 10B | 4M | 120 | 7.7 | 4.1 | 2.8 | 0.8 |
| D8M | D4M at 18B | 8M | 120 | **6.3** | 4.1 | 1.7 | 0.5 |

Means over each arm's last 200 iterations. D8M peaks at 24.7 GiB of GPU
memory, the same as D4M.

**Window means.** Each level is the per-game mean over five snapshots,
compared on the same games with the window before it:

| Arm | Window | Level | Change from the previous window [95% interval] |
| --- | --- | ---: | ---: |
| D2M | 11–15B | 0.0997 | |
| D2M | 16–20B | 0.0978 | −0.0018 [−0.0026, −0.0010] |
| D2M | 21–25B | 0.0954 | −0.0025 [−0.0032, −0.0017] |
| D2M | 26–30B | **0.0940** | −0.0015 [−0.0024, −0.0007] |
| D4M | 14–18B | 0.0975 | |
| D4M | 19–23B | 0.0953 | −0.0019 [−0.0026, −0.0011] |
| D4M | 24–28B | **0.0924** | −0.0029 [−0.0035, −0.0023] |
| D4M | 29–33B | 0.0927 | +0.0003 [−0.0003, +0.0010] |
| D8M | 18–21B | 0.0971 | |
| D8M | 23–27B | 0.0941 | −0.0031 [−0.0038, −0.0024] |
| D8M | 28.5–32.5B | 0.0933 | −0.0009 [−0.0015, −0.0003] |

**Matched comparisons** (negative means the first is better):

| Comparison | Games per seat | Difference [95% interval] |
| --- | ---: | ---: |
| D8M − D4M, 28.5–32.5B against 29–33B windows | 293,000 | +0.0006 [−0.0002, +0.0015] |
| D4M at 25B − D8M at 25.4B | 376,000 | +0.0008 [−0.0001, +0.0017] |
| D4M at 21B − D8M at 21.3B | 400,000 | −0.0000 [−0.0008, +0.0007] |
| D4M at 19B − D8M at 19.3B | 359,000 | +0.0001 [−0.0006, +0.0008] |
| D4M − D2M, 29–33B against 26–30B windows | 294,000 | −0.0014 [−0.0024, −0.0003] |
| D4M at 30B − D2M at 30B | 310,000 | −0.0012 [−0.0026, +0.0001] |
| D4M at 26B − D2M at 26B | 367,000 | −0.0032 [−0.0044, −0.0020] |
| D4M at 22B − D2M at 22B | 415,000 | −0.0030 [−0.0042, −0.0019] |
| D8M at 32.6B − D4M at 18B (D8M's fork) | 306,000 | −0.0053 [−0.0065, −0.0041] |
| D4M at 33B − D4M at 17B | 283,000 | −0.0066 [−0.0079, −0.0052] |
| D2M at 30B − D2M at 15B | 284,000 | −0.0067 [−0.0081, −0.0053] |
| D4M at 33B − A2 fork point | 87,400 | **−0.0400** [−0.0432, −0.0369] |

- **The 02:40 floors were flat steps.**
  - D2M was flat from 10B to 17B (7B, 3,500 updates), then fell 0.006.
  - D4M was flat from 14B to 19B, then fell 0.005.
  - This is the third time a plateau call in this note has failed (at 5B,
    at 7B, and now). Flat stretches can last at least 7B at 2M edges per
    update. A depth-one curve alone cannot show a floor at this horizon.
- **The noise-floor reading in section 6 is wrong.** It predicted that 8M-edge
  updates would settle below 4M. Instead D8M and D4M are level at every
  matched point over 14B. Above 4M, a larger update buys speed, not a better
  policy per edge.
- **D4M's lead over D2M is shrinking.** D4M led by 0.003 from 21B to 26B, and
  by 0.0012 [−0.0026, +0.0001] at 30B. Its last window is flat. That is
  another flat step, or D2M catching up; it is too early to say which.
- **Per training minute D8M is best**, and D4M close. Since D at 3B, D8M
  reached 0.093 in 232 minutes. D4M was at about 0.093 at the same time, and
  D2M at about 0.094–0.096.
- **The drops started at about the same wall-clock time in all three arms.**
  D2M, D4M and D8M all started falling between 04:00 and 05:00 UTC, though
  they were at 17B, 19B and 19B. I checked for a hidden change:
  - The evaluator uses the same method, game seed and code as before. Its
    queue restarted at 03:21, but D4M snapshots scored after that (03:39,
    03:46) still read 0.0976 and 0.0973.
  - Snapshots fit O4 in a separate process from frozen inputs, so Codex's
    03:53 change of snapshot frequency does not touch training.
  - The training logs show no discontinuity at the 03:53 restart: the same
    edges, roots, LR, losses and fit metrics before and after.

  It looks like a coincidence. The J result below is an independent check.

**Fitting and averaging diagnostics.**
- The magnitude of movement relative to the old-to-target gap is about 0.41
  for D2M, D4M and D8M; this is not gap closure. The residual error after an update, relative to
  before, rises slightly with update size: 1.03, 1.05 and 1.07. With 120
  steps of 4,096 rows, each network draws 491,520 rows. The roughly 890k
  D8M regret rows are the **total across both players**, not each player's
  dataset. A later D8M update has about 324k P1 rows and 565k P2 rows,
  giving about 1.52 and 0.87 draws per retained row respectively. The earlier
  0.55-pass estimate pooled the denominators incorrectly.
- The averaging lag keeps growing:

| Snapshot | From before the A2 fork | From the last 1B edges | Edges back that hold half the weight |
| --- | ---: | ---: | ---: |
| D2M at 15B | 17% | 5.9% | 8.8B |
| D2M at 30B | 8.5% | 3.5% | 15.2B |
| D4M at 33B | 8.1% | 3.0% | 17.3B |
| D8M at 32.6B | 8.4% | 2.9% | 17.4B |

  Roughly half the estimated global historical weight is from before about
  15B; this is not a rolling average starting at 15B, and individual
  information sets can have different effective histories.
  Part of the overnight gain may simply be the average catching up with
  policies trained much earlier. That would also explain why progress keeps
  arriving slowly, whatever the recipe.

**Against J.** D4M at 33B wins **53.41%** [53.37, 53.46] (53.27% as first
player, 53.55% as second), against 53.34% for D4M at 17B: +0.07 [0.01, 0.14].
J does not use the depth-one evaluator, so this independently confirms that
the overnight gain is real and not a scoring change. It is small: each 0.01
of depth-one score is now worth about 0.1 points against J.

## 8. Suggested next steps

**Later review:** [plateau diagnosis and next tests](../../explainers/69_claim_plateau_diagnosis_and_next_tests.md)
revisits these recommendations using the overlapping fitting histories and
deployed code. In particular, the fitting objective differs from `e/n`, and
the following recipe is a useful reference rather than a settled optimum.

**In Codex's queue now:** D8M, D4M and D2M cycle in 1B blocks
(`scripts/run_cfr69_plateau_followup.sh`). D, D24 and D10 are paused with
their checkpoints kept; F, L, LF, M and DL are settled.

The recipe question is mostly answered. Use large updates (4M–8M edges), 120
regret and 30 strategy steps, and LR 3e-4. What is left is wall-clock cost
and the averaging. In order of expected payoff:

1. **Make D8M the main line and stop rotating.** Rotation and frequent
   snapshots cost about 3.4 of every 11.9 wall-clock minutes per 1B.
   - Run D8M alone in long blocks, and snapshot O4 every 3B instead of
     every 1B.
   - That should take D8M from about 9.7 to about 7 wall-clock minutes per
     1B, roughly 35% more edges per hour.
   - Pause D2M. Keep D4M's checkpoint as the comparison.
2. **Test the averaging, because it is the cheapest possible gain.** The last
   1B holds 3% of the average, and half its weight is 17B edges old.
   - Score the current policy (regret matching on the regret network) at two
     or three D8M snapshots. The runner already has `publish_current`. If
     the current policy is well below the average, the average is holding
     the score back.
   - Then fork D8M twice: one copy with every existing reservoir weight
     multiplied by about 0.25 at the fork, which discounts all history
     before it, and one unchanged.
   - Longer term, weight new rows by cumulative edges rather than by
     iteration number, so that the averaging horizon follows the work done.
3. **Make traversal cheaper.** At 8M edges it is two thirds of training time,
   about 4.1 minutes per 1B edges at every update size.
   - Unit regret weights may make sparser opponent expansion workable, where
     the old weights needed wide trees. Try full/4/4 or full/8/4 as a D8M
     fork.
   - Compare against D8M by score per training minute, not per edge, since
     sparser trees change what an edge buys.
4. **D8M at LR 6e-4 or 1e-3.** D10's late LR gain at 1M has not been tested
   at large updates.
5. **D8M with 240 regret steps.** Its per-player fitting coverage is lower
   than the smaller-update arms, and its residual error is creeping up. 240
   steps would add about 1.7 minutes per 1B.
6. **A from-scratch schedule.** This lineage got from 0.131 to 0.091 with
   27B extra edges by stepping 200k → 1M → 2M → 4M/8M. A fresh run that
   doubles the update size every 3–5B, without the long 200k phase, would
   show how much of that is needed. It is the right production recipe if it
   matches.

Stop calling plateaus from depth-one curves at this scale. Three plateau
calls in this note have failed. The longest flat stretch, D2M's 7B, and
D4M's 5B were both followed by drops. Use window comparisons, and judge
recipes over 10B or more.

## 9. Regret-fit trajectories through the later flat stretch

**Complete overlapping histories.** This is the main comparison. A2_L10 and
A2_L3 supply the shared early history; D, D2M, D4M and D8M each show **all**
their logged updates, including those made after a child forked. In particular,
D2M continues beyond D4M's 16B start and D4M continues beyond D8M's 24B
start. Lines overlap on the same cumulative-edge axis rather than being cut at
the fork. Player 1 and player 2 have separate columns; line colour denotes
the recipe. The middle row has a log scale, and dashed lines are the pre-fit
gap, solid lines the post-fit gap.

![Complete overlapping regret-fit histories from the original run through D8M](../../figures/cfr69_overlapping_regret_fit.png)

At matched late edge counts, larger-update arms have a higher `e/n` ratio:
D2M is near 1.00/1.05 (P1/P2), D4M near 1.02/1.07 and D8M near 1.04/1.09.
This is not a ranking of policy quality: their sampled target distributions,
number of rows per update and fork histories differ, and D4M/D8M published
better policies than D2M over much of their overlap. All three show modest
upward drift *within* their own runs. The fit diagnostic therefore raises a
real question about the regret objective, but cannot by itself tell us which
update size is best or why the policy score flattened.

**Single ancestor chain.** The next plot joins only the actual
ancestor segments: A2_L10 from iteration 1, A2_L3_FORK from 20,001, D from
30,001, D2M from 33,001, D4M from 36,501 and D8M from 38,501. The shaded
bands and vertical lines mark recipe changes. Other arms continued separately;
**this view deliberately omits those overlapping continuations**. It is useful
for seeing the particular sequence of checkpoint inheritance, not for comparing
arms at the same edges.

![Regret fitting from iteration one along the D8M ancestor chain, with recipe changes marked](../../figures/cfr69_full_lineage_regret_fit.png)

Early A2 fitting reduces the same-update absolute target gap (`e/n < 1`). The
ratio rises gradually along the lineage; player 2 crosses 1 in D2M, and both
players are above 1 in D4M and D8M. There are also jumps at recipe changes,
especially when update size grows. Raw minibatch MSE falls at several of those
forks despite the rising `e/n`; neither metric alone ranks the resulting
policies. Importantly, the published policy improved substantially during
parts of D2M, D4M and D8M where `e/n` was already at or above 1. Thus the
full history supports **gradually worsening fit to each sampled target**, not
a unique regret-fitting failure beginning at 30B.

**Late-fork zoom.** The second figure keeps each continuation separate rather
than stitching the ancestor path, making within-recipe changes easier to see.
The plots summarize training-log records available on 17 October in 250M-edge
bins. The overlap and zoom include every record from each displayed run; the
ancestor plot selects the inherited intervals above. Lines are five-bin
rolling medians; faint points are the bin
medians in the zoom. Its vertical dotted line marks 30B edges, not a change in
the recipe.
Each arm starts at a different parent checkpoint, so compare trends within an
arm rather than absolute loss values across arms.

![Per-player regret-fit residual ratio, normalized before/after gaps, and minibatch loss against cumulative sampled own-claim edges](../../figures/cfr69_plateau_regret_fit_progress.png)

Here `n` is the old network's absolute gap to this iteration's aggregated
targets, `e` is the new network's gap to those same targets, and both are divided
by the target's absolute magnitude. The top row plots `e/n`: below 1 means the
fit reduced this L1 gap; above 1 means it increased it. The middle row shows
`n` (dashed) and `e` (solid) separately. These are **training-iteration targets
at visited information sets**, not an independent policy-quality test. The
optimizer minimizes MSE, not this L1 metric.

| Arm | `e/n`, 25–30B (P1 / P2) | `e/n`, 35–40B (P1 / P2) |
| --- | ---: | ---: |
| D2M | 0.994 / 1.048 | 1.000 / 1.055 |
| D4M | 1.019 / 1.069 | 1.024 / 1.077 |
| D8M | 1.041 / 1.089 | 1.046 / 1.094 |

These are means of quarter-billion-edge bin medians, not confidence intervals.
For D2M, the final window covers only about 35–37B; D4M and D8M extend to
roughly 39B. The same pattern appears in both players: the residual ratio
creeps upward over time, particularly for player 2, but there is **no sudden
break at 30B**. In D8M the ratio is already above 1 before 30B, while its
published policy was still improving. The rising raw minibatch MSE in the
bottom row is also not, on its own, evidence of deteriorating policy learning:
the targets and their scale change as training proceeds.

The result is more concerning than a flat fit-loss curve would be: the network
moves about 40% of the old-to-target gap in absolute magnitude, yet does not
reliably reduce the L1 gap on those same targets. That does **not** prove that
more fitting steps would improve the average policy. A useful next diagnostic
is to compare the sampled-target update with the resulting action probabilities
at strategically sensitive, near-zero-regret decisions, then run a matched
extra-fitting continuation if the target itself looks trustworthy.

## Seat-level depth-one scores

The evaluator stores the depth-one CALL responder's win rate separately when
it **starts** (`p_first`) and **moves second** (`p_second`). Their sum minus one
is the combined discovered score. In the first panel the *tested policy moves
second*; in the second it *moves first*. These are not position-specific
exploitabilities: each also contains the game's unknown positional value, and
the responder is approximate. We plot raw probabilities rather than logs.

![Depth-one CALL responder win probability by seat, seat gap, and combined score](../../figures/cfr69_plateau_seat_scores.png)

Both seat scores fall strongly along the earlier lineage. In the late forks,
roughly 26–40B cumulative own-claim edges, `p_second` continues to fall while
`p_first` is nearly flat. For example, averaging scored D4M snapshots in
26–30B versus 35–40B gives `p_first` 0.5492 to 0.5481, and `p_second`
0.5454 to 0.5442 (four snapshots per window). D2M and D8M show a similar
direction, though their windows are small and share checkpoint ancestry.
This suggests that the tested policy's **first-player side** is still improving
against this responder, while its second-player side contributes more to the
late floor. The first-minus-second panel fluctuates, so we do not infer a
precise difference in improvement rate without seat-specific intervals or
paired comparisons. There is no clear late degradation in either seat.

This is separate from the P1/P2 *regret-fit* metrics above: the responder's
first-seat score probes the trained policy's second-seat play, and vice versa.

## Data and reproduction

- [`cfr69_plateau_forks_20261016.json`](../../data/cfr69_plateau_forks_20261016.json):
  every scored snapshot (evaluator VM, 18 October 10:56 UTC) with edges,
  roots, minutes, game counts and policy hashes. It also holds all recipes,
  the paired differences (including the window means in sections 6 and 7),
  and the averaging-weight shares.
- Figures: `python scripts/plot_cfr69_plateau_forks.py` and
  `python scripts/plot_cfr69_plateau_main_line.py`.
- Seat-score figure: `python scripts/plot_cfr69_plateau_seat_scores.py plot`.
  The compact source is
  [`cfr69_plateau_seat_scores_20261017.json`](../../data/cfr69_plateau_seat_scores_20261017.json),
  exported from the evaluator's `summary.json` and `READY.json` files with
  `python scripts/plot_cfr69_plateau_seat_scores.py export --root artifacts/cfr69_lr_screen_eval --output /tmp/cfr69_plateau_seat_scores_20261017.json`.
- Regret-fit figure: `python scripts/plot_cfr69_plateau_regret_fit_progress.py plot`.
  The small binned data file is
  [`cfr69_plateau_regret_fit_20261017.json`](../../data/cfr69_plateau_regret_fit_20261017.json).
  Regenerate it on the trainer with `python scripts/plot_cfr69_plateau_regret_fit_progress.py extract --runs-root artifacts/cfr69_plateau_forks_20261016 --output /tmp/cfr69_plateau_regret_fit_20261017.json`,
  then copy that JSON back before plotting.
- From-start lineage figure: `python scripts/plot_cfr69_plateau_regret_fit_progress.py plot-lineage`.
  The binned data are
  [`cfr69_full_lineage_regret_fit_20261017.json`](../../data/cfr69_full_lineage_regret_fit_20261017.json).
  Extract on the trainer with `python scripts/plot_cfr69_plateau_regret_fit_progress.py extract-lineage --runs-root artifacts --output /tmp/cfr69_full_lineage_regret_fit_20261017.json`,
  then copy that JSON back before plotting.
- Full overlapping histories: `python scripts/plot_cfr69_plateau_regret_fit_progress.py plot-overlap`.
  The binned data are
  [`cfr69_overlapping_regret_fit_20261017.json`](../../data/cfr69_overlapping_regret_fit_20261017.json).
  Extract on the trainer with `python scripts/plot_cfr69_plateau_regret_fit_progress.py extract-overlap --runs-root artifacts --output /tmp/cfr69_overlapping_regret_fit_20261017.json`,
  then copy that JSON back before plotting.
- [`cfr69_plateau_forks_vs_J_20261016.json`](../../data/cfr69_plateau_forks_vs_J_20261016.json):
  the head-to-head results in section 4, with policy checksums.
- Local copies of the policies played against J (averaged O4 policies,
  checksums verified against the evaluator):
  `artifacts/cfr69_plateau_{C_45000i,D_33000i,D24_36000i,D2M_34500i,D2M_36500i,D4M_38250i,D4M_42250i,D8M_42752i}/`.
- The regret-fit measures in section 6 are the `regret_fit_metrics` fields
  (`r` and `e`/`n`) of each arm's `training.jsonl` on the trainer, averaged
  over both players and 500- or 2,500-iteration windows. The timing and
  wall-clock breakdown in section 7 uses the same files plus `q_fit.jsonl`
  and `snapshots.jsonl`, from 06:00 to 12:00 UTC.

## Follow-up: wider expansion versus more regret fitting

The D2M and D4M continuations were paused on 17 October. D8M continues as the
reference. Two new arms start from an immutable copy of D8M's iteration-40,576
checkpoint, with the same 8M intended claim edges per iteration, unit regret
record weights, fixed `3e-4` regret LR, 30 online strategy steps, Q-fit cadence,
and O4 procedure:

| Arm | Own-claim expansion | Regret steps per player/iteration | Question |
| --- | --- | ---: | --- |
| D8M | full/8/8 | 120 | Continuing reference |
| D8M_W16 | full/16/16 | 120 | Does more breadth improve the sampled regret targets at equal intended edges? |
| D8M_F480 | full/8/8 | 480 | Does fitting the same iteration's records four times as much help? |

Each regret step draws a batch of 4,096 rows with replacement. Thus F480 uses
four times as many optimizer steps and row draws, **not** four times as many
distinct traversals or records. Its learning rate and optimizer state are
unchanged. W16 resets its traversal microbatch controller to a safe initial
size; the edge-budget controller subsequently adapts roots per iteration to
the wider tree. Both arms are scored by the existing depth-one CALL-leaf
evaluator, with O4 snapshots every 128 iterations (about 1.024B intended
edges). Compare scores against total sampled edges and full wall time, not
iterations alone.

### Preliminary results, 17 October 21:57 UTC

All three arms reached iteration 42,496, roughly 56B sampled own-claim edges.
The depth-one CALL score is lower-is-better. The 95% intervals below describe
evaluation sampling only, not training-seed uncertainty.

| Arm | Score | 95% evaluation interval | Measured training minutes | Mean of last five snapshot scores |
| --- | ---: | ---: | ---: | ---: |
| D8M | 0.08753 | 0.08541–0.08966 | 528.8 | 0.08723 |
| D8M_W16 | 0.08715 | 0.08504–0.08927 | 527.0 | 0.08709 |
| D8M_F480 | 0.08606 | 0.08395–0.08816 | 588.9 | 0.08662 |

The common fork was at iteration 40,576, about 40.61B edges. Since the first
post-fork snapshot, F480 used 145 measured training minutes versus 89 for D8M
and 86 for W16. These times exclude O4 refits and checkpointing. F480's modest
edge-matched lead is therefore not a demonstrated *time*-matched gain. At the
latest snapshot, same-game paired differences against D8M were −0.00127
(95% interval −0.00270 to +0.00016) for F480 and −0.00031
(−0.00156 to +0.00093) for W16. Neither interval excludes zero. F480 was
clearly ahead at iteration 42,240 (paired difference −0.00294), but the lead
was smaller at the next two snapshots; W16 alternated between ahead and behind.
Snapshot comparisons are repeated, correlated looks, not independent seeds.

At similar 8M sampled edges per iteration, W16 traverses about 2.3× fewer
roots and produces about one-third fewer regret records than D8M; its sampled
claim-edge fraction rises from roughly 0.26 to 0.47. Wider expansion thus
trades root/infoset coverage for more within-root breadth. The near-equal
scores do not yet show that this trade is beneficial. All arms improved from
roughly 0.092 near the fork to 0.085–0.088, so these data do not support a
hard depth-one-score floor. Keep the arms running for a longer trend rather
than selecting the best isolated checkpoint.

### Window comparisons, 18 October 01:10 UTC (Claude)

![Main line from the A2 fork through D, D2M, D4M and D8M by total edges, with J results; D8M and its forks (W16, F480, L6, S8X2 and the 24M-edge K24 forks) by edges and by training time](../../figures/cfr69_plateau_main_line.png)

All three arms have reached iteration 43,264, about 62B edges (21.5B since
the fork). Per-game means over five snapshots, paired on the same games;
negative means the first is better:

| Comparison | Games per seat | Difference [95% interval] |
| --- | ---: | ---: |
| W16 − D8M, 58–62B | 230,000 | +0.0006 [−0.0004, +0.0017] |
| F480 − D8M, 58–62B | 197,000 | +0.0005 [−0.0008, +0.0017] |
| F480 − W16, 58–62B | 197,000 | −0.0004 [−0.0015, +0.0008] |
| W16 − D8M, all 21 snapshots, 41.7–62B | 230,000 | +0.0001 [−0.0005, +0.0006] |
| F480 − D8M, all 21 snapshots, 41.6–62B | 197,000 | −0.0004 [−0.0012, +0.0003] |
| F480 − W16, all 21 snapshots | 197,000 | −0.0006 [−0.0012, +0.0001] |
| D8M, 53–57B − 48–52B | 237,000 | −0.0023 [−0.0030, −0.0016] |
| D8M, 58–62B − 53–57B | 230,000 | −0.0003 [−0.0010, +0.0003] |
| W16, 58–62B − 53–57B | 232,000 | −0.0002 [−0.0008, +0.0004] |
| F480, 58–62B − 53–57B | 197,000 | +0.0009 [+0.0002, +0.0017] |
| D8M, 58–62B − 41.6–45.7B | 230,000 | −0.0045 [−0.0056, −0.0034] |

- **Neither fork beats D8M.** Over all 21 snapshots, W16 is level and F480
  is 0.0004 ahead, with an interval that includes zero. F480's apparent lead
  at 21:57 has gone: over the latest window it is level or slightly behind.
- **F480 costs much more.** Per 1B edges since the fork, D8M took 6.2
  training minutes, W16 6.0 and F480 10.2. By training time it is clearly
  behind (lower right panel). Four times the regret steps on the same records
  does not pay.
- **W16 is a wash.** It covers fewer roots with wider trees at the same edges
  and time, and it scores the same.
- **All three arms were flat over the last 5B.** D8M fell 0.0045 from just
  after the fork to 58–62B, but almost all of that came before 57B. On this
  lineage, D2M was flat for 7B (10–17B extra edges, 16–23B total) and D4M
  for about 5B (14–19B extra, 20–25B total) before each fell again
  (section 7), so 5B flat is not yet a floor. The three arms share their
  history up to 40.6B and are scored on the same games, so a shared flat
  stretch is weaker evidence than it looks.

### Overnight continuation, 18 October

Continue D8M and D8M_W16 in rotation. Replace D8M_F480 with D8M_L6, forked
from D8M's immutable iteration-43,648 checkpoint (65.19B sampled edges). L6
changes only the fixed regret learning rate from `3e-4` to `6e-4`; it retains
full/8/8, 8M target edges/update, 120 regret and 30 online strategy steps,
unit regret record weights, Q fitting every 12 iterations, and O4. Each arm
gets 128 iterations per turn, followed by an O4 snapshot and resumable
checkpoint. The existing depth-one CALL evaluator scores the published O4
policies. This is a late-stage LR test, not a new seed; compare L6 with D8M
at matched *additional* sampled edges from the fork, as well as wall time.

F480's rolling checkpoint and prior evaluations are retained, but it no
longer consumes training or evaluation time. W16 remains a comparison despite
its lack of a clear advantage so far. A short flat stretch is not a stopping
criterion, but a sustained L6 regression would argue against increasing LR
at this update size.

### Overnight results, 18 October around 11:00 UTC

The continuation has not broken the plateau. Over five common snapshots at
iterations 45,312–45,824 (roughly 78–82B total edges), evaluated on the same
164,000 indexed games per seat, D8M averages **0.08780**, W16 **0.08718**, and
L6 **0.09098**. Averaging each game's score across the window before computing
uncertainty gives paired differences of **L6 − D8M = +0.00318
[+0.00220, +0.00415]** and **W16 − D8M = −0.00062
[−0.00213, +0.00089]**. Higher LR is worse in this comparison; wider trees
still have no demonstrated advantage.

D8M's late window is **+0.00159 [+0.00033, +0.00285]** worse than its
58–62B window. Its second-player policy is more vulnerable to the first-seat
responder, partly offset by improvement in the other seat. These are
retrospective, single-lineage comparisons with evaluation-only uncertainty,
not independent training replications or a proof of an asymptotic floor.
Nevertheless, about 20B further edges without sustained progress weakens the
case for simply waiting or buying more fixed-LR fitting.

![Overnight scores and fitting diagnostics](../../figures/cfr69_overnight_plateau_20261018.png)

The [overnight analysis](../../explainers/69_claim_overnight_plateau_review_20261018.md)
contains the paired calculations, seat breakdown, fitting/coverage evidence,
lessons from 18 and 30 claims, and proposed next tests. No active training or
evaluation schedule was changed during this analysis.

**Later (18 October):** D8M stayed flat to 84B, W16 matched it and L6 (LR
6e-4) was worse. See [the overnight floor](2026-10-18_12-03-58_69_claim_overnight_floor_diagnosis.md).
