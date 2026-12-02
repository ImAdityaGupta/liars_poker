# Six-ply production solve: why the spikes happen, and what policy it has converged to

1 December 2026. Analysis only: no training, evaluation or VM settings were changed.
This builds on the [fixed six-ply production log](2026-11-30_04-40-00_fixed_six_ply_production.md).

## Summary

**The spikes.** In the current strategy, the five low high-card openings (High 1–5)
keep fading towards zero. Then, every 190–340 updates, all of them come back within
about eight updates. This revival is the "spike". Ten have happened so far, at updates
300, 489, 677, 953, 1,289, 1,574, 1,828, 2,027, 2,225 and 2,421. The last three gaps
were 199, 198 and 196 updates.

Each spike has the same fingerprint:

- **Take-off:** movement grows about ×1.5 per update and doubles roughly every 1.6 updates.
- **Who moves:** almost every kind of hand switches some probability from Pair 3–6 to High 1–4.
- **Afterwards:** a brief burst of two-pair openings, then a slow decay lasting about 200 updates.

The best explanation is a CFR+ effect in rarely visited branches.

1. P1 stops opening low high cards, so P2's counterfactual regrets after those openings
   grow only in proportion to that tiny reach.
2. P2's replies there become unstable. In the last 40 or so updates before every take-off,
   they flip between two different strategies on alternate updates, in bursts that keep
   growing. That flipping is a warning sign visible in the trace.
3. Then P1's root regret for those openings turns positive again, and the cycle repeats.

The trace supports this explanation but doesn't prove it, because per-action values were
never logged. The current cycle is already showing the warning sign, so the next spike is
probably due within roughly 2,620–2,660 updates.

**The policy.** P1 opens a pair on 90.4% of deals: Pair 6 34.7%, Pair 5 26.0%, Pair 4 17.7%,
Pair 3 9.6%. High 6 accounts for another 8.6%. It is far from "announce what you hold":

- One card of a rank doesn't make P1 any more likely to name that pair.
- Two cards make it much more likely; three cards almost guarantee it for ranks 4–6.
- Hands with a low pair (1s, 2s, 3s) or no pair mostly bluff Pair 5 or Pair 6.

P2's first reply is driven mainly by how many cards of the claimed rank it holds:

- P2 almost only calls when it holds none of that rank (30% of such hands call Pair 6).
- Otherwise it raises: to a higher pair over Pair 3–4, or to a two pair that uses the claimed
  rank over Pair 5–6.

The 18 most common first-two-claim sequences cover 64% of all deals.

## Data and method

- **Source:** a read-only copy of the production `upper.trace` (2.05 GB) through update
  **2,617**, taken from the VM with `scp`. The VM processes, files and settings were not touched.
  This trace stores every update's P1 opening strategy and P2 first-reply strategy for all
  246 hand classes. Plies 3+ are **not** in it, so this document covers only the first two
  claims.
- **Extraction:** `scripts/extract_pbs_six_policy_anatomy.py` reads the copy on CPU in
  60 seconds and verifies every record's SHA256. The rebuilt new average matches the
  production telemetry at update 2,617 to within **4.8 × 10⁻⁷ percentage points**.
- **Figures and numbers:** `scripts/plot_pbs_six_policy_anatomy.py` produces the figures
  and `docs/data/pbs_six_policy_anatomy_20261201.json`. Bulky intermediates are in
  `artifacts/pbs_uniform_six_20261129/policy_anatomy_20261201/anatomy.npz`, next to the
  trace copy `artifacts/pbs_uniform_six_20261129/trace_copy_20261201/`.
- **Two strategies, kept separate:**
  - The **current iterate** is the regret-matched strategy at a given update. It is the one
    that spikes.
  - The **new average** is the deployable policy: linear weights 1, 2, 3, … starting at update
    2,263, ending at 2,617, so 355 updates.
- **Units:** every probability is weighted by real deal frequencies, including card
  removal ("% of deals"). A claim is about all ten cards. For example, "High 3" means at
  least one 3 among both hands, and "Pair 6" means at least two 6s.

---

# Part A: the spikes

## A1. The phenomenon, and its clock

![Spike timeline](../../figures/pbs_six_anatomy_spike_timeline.png)

**What this shows:** whether the spikes are one repeating event, and whether they keep a
regular rhythm.

**How to read it.** The top panel is the current iterate on a log scale:

- blue is the share of deals opened High 1–5;
- orange is the share opened with two pair, trips or a full house;
- grey lines mark the spike peaks, and the numbers between arrows are the gaps between spikes.

The bottom panels show the gaps, and the High 1–5 level just before and at each spike.

**What it shows.**

- **Shape:** every spike is a sawtooth. The rise is nearly vertical and the decay is slow
  and smooth. A short orange burst comes with each spike, so dormant openings wake up
  together.
- **Gaps:** they grew from 189 to 336 updates, then settled at **199, 198, 196**.
- **Floor and peak:** the floor before each spike falls steadily, from 18% to 0.33%. The
  peak has stopped shrinking at about 2.5–2.7%, so the spikes are not dying out.
- **The clock counts updates, not time.** Update time rose from 23.4 s to about 28 s at
  the averaging migration, yet the gaps stayed at about 197 updates. Checkpoints run every
  3,000 s, which is 107–128 updates and doesn't match. The averaging reset after 2,262 also
  made no difference: the 2,421 spike looks like the earlier ones. That fits, because
  regrets were never reset.

## A2. One spike, update by update

![One spike zoomed](../../figures/pbs_six_anatomy_spike_zoom.png)

**What this shows:** how fast the take-off is, and whether P1 or P2 moves first.

**How to read it.**

- **Left:** how far each strategy moves between consecutive updates, as deal-weighted L1
  distance on a log scale.
  - Blue: P1's opening.
  - Orange: P2's replies to pair openings.
  - Green: P2's replies to High 1–5 openings.
- **Right:** the probability of opening High 1–5 within each hand shape. Thick lines average
  each pair of consecutive updates; faint lines are raw.

**What it shows.**

- **No slow build-up:** before the spike, the movement is flat at about 10⁻³.
- **Explosive take-off:** about ten updates before the peak, movement grows ×1.54 per update.
  That is a straight line on the log plot, so it is exponential.
- **Neither player leads:** P1's opening and both sets of P2 replies rise together, so this
  is a coupled instability.
- **Every hand shape takes part:** each moves from roughly 0.3–0.6% to 2–4% High 1–5.
  Section A4 shows the split.

## A3. The warning sign: an alternating zigzag

![Warning sign](../../figures/pbs_six_anatomy_spike_warning.png)

**What this shows:** whether anything predicts a spike before it starts.

**How to read it.**

- **Left:** how many different replies P2 uses after a High 3 opening, averaged over hands.
  Orange dots are even-numbered updates and blue dots are odd-numbered ones.
- **Right:** for each of the last four full cycles and the current one, the size of that
  zigzag after High 1–4 openings, against updates since the previous spike. The zigzag is
  the distance of each point from the average of its two neighbours, shown as the maximum
  over 8 updates on a log scale.

**What it shows.**

- **A two-state flip:** in the last ~60 updates before the 2,421 peak, P2's replies after
  High 3 alternate between two states. Odd updates stay at about 11 replies; even updates
  climb to 18–29.
- **The bursts grow:** each burst of flipping is larger than the one before, roughly every
  30 updates, until take-off.
- **Every cycle shows it:** the zigzag fades for ~30 updates after a spike, then grows
  again, in the same way each time.
- **Prediction:** the current cycle (orange) is at about 2 by update 2,617, 196 updates in.
  Earlier cycles reached that level 20–40 updates before take-off. The next spike should
  therefore come at about **update 2,620–2,660**. If none appears by ~2,700, the "regular
  clock" picture needs revisiting.

An alternating flip like this is the classic sign of a regret-matching player whose regrets
in a region are too small to hold its strategy steady. One update's increment flips the
strategy; the next update's flips it back.

## A4. The same fingerprint every time

![Spike fingerprint](../../figures/pbs_six_anatomy_spike_fingerprint.png)

**What this shows:** which openings gain and which lose at a spike, and whether that is the
same every time.

**How to read it.** Rows are opening claims and columns are updates relative to each peak.
The colour is the average change, over the seven spikes from 953 onwards, compared with
15–30 updates before the peak. Red means more often; blue means less often.

**What it shows.**

- **Gainers:** High 1–4, each up about 0.6–0.7 pp, plus Pair 1 (+0.3) and High 5 (+0.3).
- **Losers:** Pair 5 and Pair 6, down about 1.4 pp at the peak, then Pair 4 (−0.9), Pair 3 (−0.5) and High 6 (−0.5).
  High 6 is not one of the dormant openings: it gives up share to the low high cards.
- **Two pair:** a brief burst, up to +1.3 pp, lasting only a few updates.
- **Afterwards:** the red rows fade slowly over the next 60 updates.

## A5. Which hands carry the spike?

![Who carries the spike](../../figures/pbs_six_anatomy_spike_who.png)

**What this shows:** whether a particular kind of hand drives the spike, for example
"no-pair hands bluff with High 3".

**How to read it.** For each hand shape there are three bars:

- grey: its share of deals;
- blue: its share of the extra High 1–5 probability at the peak;
- orange: its share of the extra two-pair-or-higher probability.

**What it shows.**

- **Broad participation:** every shape contributes roughly in proportion to how often it is
  dealt.
- **No-pair hands are slightly over-represented:** 19% of the High 1–5 revival from 14% of
  deals.
- **Largest single movers:** each no-pair hand is common (2.4% of deals apiece), so the six
  no-pair hands individually move the most. Early in each take-off they mostly move to High 3.
- **The onset is broad too:** measured 8–16 updates before the peak, the split looks the
  same. A more accurate description is "the whole opening range briefly re-mixes towards
  low high cards", not "one hand type changes its mind".

## A6. The slow phase

![Cycle](../../figures/pbs_six_anatomy_spike_cycle.png)

**What this shows:** what happens between spikes.

**How to read it.**

- **Left:** each of High 1–5 separately (current iterate, % of all deals, log scale) over
  the last two cycles.
- **Right:** per-update movement of P1's opening and of P2's replies after High 1–5.

**What it shows.**

- **The fade:** after each spike, High 1–4 decay smoothly, each to roughly 0.03–0.06% of deals.
- **High 5 behaves differently:** it decays more slowly and stays highest.
- **Movement between spikes:** it sits at ~10⁻³ with ~30-update ripples. These match the
  zigzag bursts in A3. Movement never builds up slowly: the take-off is abrupt.

## A7. Proposed mechanism

![Schematic](../../figures/pbs_six_anatomy_spike_schematic.png)

Two CFR+ facts suggest a cycle.

1. **A player's counterfactual regret is weighted by how often the opponent gets there.**
   Once P1 almost never opens High 1–4, P2's regret increments in those branches become
   tiny. Its regrets there stay small, so its regret-matched strategy can flip after a
   single update. That matches the alternating zigzag in A3.
2. **P1's root regret isn't reach-weighted (root reach is 1), but it is clipped at zero.**
   A dormant opening stays at exactly zero until its value overtakes the current mix.
   When it does, the action re-enters. More P1 reach means bigger P2 updates in that branch,
   and both strategies move together. That matches the coupled exponential take-off in A2.
   Once P2 has had real reach for a while, the revived openings stop paying. Their regret
   then drains back to zero at a roughly steady rate, which gives the slow ~200-update decay.

**What is ruled out:**

- **Checkpoints and publications:** the gaps are counted in updates and didn't change when
  update time rose by 20%.
- **The averaging reset:** regrets were kept, and the post-reset spike looks like the others.
- **The uniform-policy fallback:** the earlier audit showed no root hands fall back to it.

**What is not proven:** that this exact chain is the cause. The trace stores strategies, not
counterfactual values or regret magnitudes, and the deeper plies aren't traced at all. A
cheap confirmation for one cycle would log two things:

- the root's (value of High 3 − value of the current mix) for the no-pair hands;
- the size of P2's positive regrets after High 3.

The prediction is that the first creeps up to zero exactly as the zigzag grows. This would
need a small logging hook in the trainer, so it hasn't been done.

## A8. Does it matter for the policy we would deploy?

- **Only a little.** The new average opens High 1–5 on **0.87%** of deals, while the current
  iterate between spikes is at ~0.33%. Most of the gap is spike residue. The last spike
  window (10 updates before to 40 after) holds 13.9% of the new average's weight but supplies
  **29.8%** of its High 1–5 probability.
- **Everywhere else, average and current agree.** The per-hand distance between the new
  average and the current iterate at 2,617 is only **0.6 pp** (section B9).
- **Practical advice:**
  - Don't evaluate or export the **current iterate** within ~50 updates after a spike.
  - The **average** is the right policy to deploy, as planned.
  - The spike is a property of this run, not a crash.
  - Changing the training rule (for example discounted or predictive CFR+) would be a
    separate decision; nothing was changed.

---

# Part B: the converged policy (new average, updates 2,263–2,617)

## B1. The opening menu

![Opening menu](../../figures/pbs_six_anatomy_policy_menu.png)

**What this shows:** what P1 opens with, and how honest each claim is from P1's own cards.

**How to read it.** Each bar is one opening's share of all deals. Its segments split that
share by how many cards of the named rank P1 holds: 0, 1, 2 or 3 or more. For High 6,
holding ≥1 six already makes the claim true; for a pair, holding ≥2 does.

**What it shows.**

- **The menu:** Pair 6 34.7%, Pair 5 26.0%, Pair 4 17.7%, Pair 3 9.6%, High 6 8.6%, Pair 2 2.3%.
- **The rest is tiny:** High 1–5 0.87% (mostly spike residue), two pair or higher 0.15%
  (almost all quads, held by players with four of a kind). Pair 1 is 0.14%.
- **Most pair openings aren't backed by P1's own cards:** for Pair 6, P1 holds none of
  that rank 31% of the time, one card 32% and two or more 37%. Pair 5 is similar (29/31/40).

## B2. Holding drives naming only from two cards up

![Holding effect](../../figures/pbs_six_anatomy_policy_holding.png)

**What this shows:** how strongly holding cards of a rank drives naming that rank.

**How to read it.**

- **Left:** P(open Pair r | P1 holds k cards of rank r), with one row per rank and one
  column per k.
- **Right:** P(open High 6) by how many sixes P1 holds.

**What it shows.**

- **One card does nothing.** Holding exactly one card of rank r makes P1 *no more* likely to
  open Pair r than holding none, and for 5s and 6s slightly less (Pair 6: 30% → 25%). This is
  despite one card raising the chance that Pair r is true from about 27% to about 62%.
- **Two cards help a lot; three almost decide it.** Two cards raise the probability to
  38–68% for ranks 4–6. Three cards push it to 87–99%.
- **Four cards:** P1 usually claims quads instead, which is certain to be true.
- **High 6 is a filler opening.** It is used on 9–10% of deals without a pair of sixes,
  4.5% with two sixes, and almost never with three.

## B3. Opening atlas: what each kind of hand opens

![Opening atlas](../../figures/pbs_six_anatomy_policy_atlas.png)

**What this shows:** a complete map from hand to opening.

**How to read it.** There is one heatmap per hand shape. Rows give the natural key for that
shape (missing rank, pair rank, trips rank and so on); columns are opening groups. Each cell
is the % of that row's deals; blank cells are below 0.5%.

**What it shows.** Read the rules down the panels.

- **No pair (14.5% of deals): bluff a high pair.**
  - Holding a six and missing a 1–4: Pair 6 32–39%. Missing a 5 (12346): Pair 4 29%, Pair 5 23%, Pair 6 16%.
  - Holding no six (12345): **never** Pair 6. It uses Pair 5 45%, Pair 4 26% and Pair 3 14%.
- **One pair (54% of deals): it depends on the pair.**
  - Pair of 4s, 5s or 6s: name it (41%, 57%, 72%).
  - Pair of 1s, 2s or 3s: mostly bluff up (Pair 6 36–40%, Pair 5 21–24%). The 3s still name
    their own pair 21% of the time.
- **Two pair (20%): usually name the higher pair if it's a 5 or 6.**
  - 6611–6633: Pair 6 70–78%. 5511–5533: Pair 5 52–65%.
  - Exceptions: **5544 opens Pair 4 (46%) more than Pair 5**, and 6655 splits Pair 5 47% /
    Pair 6 38%.
- **Trips (9%): name the pair of your trips if it's 3 or higher** (70%, 92%, 95%, 99% for
  3s–6s). With three 1s or 2s, P1 instead mixes High 6 (26–27%) with high pair bluffs.
- **Full house (1.7%):** the same rule, a little weaker.
- **Four of a kind (0.3%):** claim quads for 3s–6s (40–100%). Four 1s never claim quads and
  play low claims instead.

## B4. A lone six matters, in opposite directions

![Lone six](../../figures/pbs_six_anatomy_policy_lone_six.png)

**What this shows:** how holding exactly one six changes the high-pair bluff.

**How to read it.** The hands are one-pair hands whose pair is 1–5, split into those holding
no six (pale bars) and those holding exactly one six (solid bars). Each group shows the
probability of opening Pair 6 (blue) and Pair 5 (orange).

**What it shows.**

- **One-pair hands with a low pair:** holding a lone six **halves** the Pair 6 bluff (61% →
  26% with a pair of 1s) and moves it to Pair 5 (12% → 32%).
- **No-pair hands (B3) go the other way:** without a six they *never* open Pair 6.
- So there is no simple "blocker" rule. My guess is that this has to do with later plays,
  for example raising to two pair or full houses that use the six. The first-two-ply trace
  can't test that, so treat it as an observed fact, not an explanation.

## B5. What the opening tells P2

![Reveal](../../figures/pbs_six_anatomy_policy_reveal.png)

**What this shows:** how much each opening reveals about P1's hand.

**How to read it.** Each cell is the expected number of cards of each rank in P1's hand,
given the opening. The colour shows the difference from the unconditional 0.83.

**What it shows.**

- **Openings reveal little.** "Pair r" raises P1's expected count of r from 0.83 to only
  1.10 (Pair 6) up to 1.33 (Pair 2). Other ranks fall slightly, to 0.67–0.84.
- **High 6 suggests low cards:** it points slightly towards 1s and 2s (0.93–0.94) and away
  from 6s (0.71).
- **Pair 6 is the least revealing opening**, and it is also the most common one.

## B6. How honest are the openings, and when does P2 call?

![Truth and calls](../../figures/pbs_six_anatomy_policy_truth.png)

**What this shows:** how often each opening is true, and whether P2's calls are well
targeted.

**How to read it.**

- **Left:** for each opening, three rates:
  - light blue: true from P1's own five cards;
  - dark blue: true on all ten cards;
  - red: true on all ten cards, in the deals where P2 calls.
- **Right:** how often P2 calls immediately.

**What it shows.**

- **Pair openings are true 65–70% of the time,** compared with 56% for a random pair claim.
  Only 36–44% are guaranteed by P1's own cards.
- **P2's calls are well targeted.** When P2 calls, the claim is true only 50–57% of the time,
  so calls are close to break-even. That is what we'd expect if calling and raising have
  similar value at equilibrium.
- **Calls are rare.** Pair 6 is called 12.4%, Pair 5 6.3%, Pair 4 2.6%; Pair 3 and below
  under 1%. High 6 is never called.

## B7. P2's first reply depends on its holding of the claimed rank

![Response by holding](../../figures/pbs_six_anatomy_policy_response.png)

**What this shows:** how P2 decides its first reply.

**How to read it.** There is one panel per opening. Each bar is a group of P2 hands defined
by how many cards of the claimed rank P2 holds; below it is that group's share of P2's hands
after the opening. The segments are P2's reply categories.

**What it shows.**

- **After Pair 6:**
  - **No sixes (41% of hands): call 30%**, otherwise raise to two pair.
  - **One six:** two pair, mostly "other" two pair (50%) or a 66xx two pair (31%); almost
    never call.
  - **Two sixes:** 66xx two pair 77%.
  - **Three sixes:** trips 34%, the rest 66xx two pair.
- **After Pair 5:** no fives → call 15% or raise to Pair 6 (45%). One five → mostly Pair 6.
  Two or more → 55xx two pair or trips.
- **After Pair 4:** no fours → call 6%. Otherwise a higher pair (Pair 5/6 about 80%), with
  44xx two pair rising with the number of fours held.
- **After Pair 3:** a higher pair 91–99% regardless of holding.
- **After High 6:** always a pair. With two or more sixes, mostly Pair 6 (56%, 91%);
  otherwise spread across Pair 3–6.

**The common rule:** P2 calls almost only when it holds none of the claimed rank. When it
holds two or more, it builds on that rank with two pair, trips or quads.

## B8. The most common opening lines

![Top lines](../../figures/pbs_six_anatomy_policy_lines.png)

**What this shows:** which first-two-claim sequences actually happen.

**How to read it.** The 18 most common (P1 opening, P2 reply) pairs, as shares of all deals.

**What it shows.**

- **Most common:** Pair 5 → Pair 6, at **12.5%** of all deals.
- **Next:** Pair 4 → Pair 6 (7.4%), Pair 4 → Pair 5 (6.9%) and Pair 6 → Call (4.3%).
- **Coverage:** together these 18 lines cover **63.8%** of deals.
- **Where the game is decided:** after any of these, the game is already at Pair 6 or two
  pair by the second claim. Strategic quality in plies 3–8 and the frozen continuation game
  matters most there.

## B9. Is the policy settled?

![Stability](../../figures/pbs_six_anatomy_policy_stability.png)

**What this shows:** whether the new average is a stable target or still moving.

**How to read it.**

- **Left:** the opening mix under the old average (updates 1–2,262), the new average and the
  current iterate at 2,617.
- **Right:** the per-hand total-variation distance from the new average, weighted by deals.

**What it shows.**

- **The opening is settled at this level.** The new average and the current iterate at
  2,617 differ by only **0.6 pp** per hand on average; the current iterate was between spikes.
- **The old average was 3.6 pp away,** mostly the 3.3% High 1–5 left over from early training.
- **Pair 3–6 have still been creeping up slowly** in each snapshot, and High 6 has risen
  slightly.

---

## Caveats

- **Only the first two claims.** The trace covers P1's opening and P2's first reply. P1's
  second action and everything deeper, including the selected extensions and the frozen
  continuation game, are not analysed.
- **This is the solver's policy, not a proven equilibrium.** The frontier still uses the
  approximate frozen 2×2 continuation game, and no exploitability bound exists for this run.
- **Seat.** These figures describe the bot as P1 (opening) and as P2 (first reply).
- **The spike mechanism is a hypothesis.** It is supported by timing, the zigzag precursor
  and the reach-weighted CFR+ update, but no per-action values are available to confirm it.

## Files

| What | Where |
|---|---|
| Extraction (CPU, local copy) | `scripts/extract_pbs_six_policy_anatomy.py` |
| Figures and numbers | `scripts/plot_pbs_six_policy_anatomy.py` |
| Key numbers | `docs/data/pbs_six_policy_anatomy_20261201.json` |
| Figures | `docs/figures/pbs_six_anatomy_*.png` (16) |
| Trace copy (2.1 GB, ignored folder) | `artifacts/pbs_uniform_six_20261129/trace_copy_20261201/` |
| Extracted arrays | `artifacts/pbs_uniform_six_20261129/policy_anatomy_20261201/anatomy.npz` |

To refresh after more training, copy `trace.json`, `upper.trace` and `environment.pt` again,
then run both scripts. Neither script touches the VM.
