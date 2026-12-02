# Opening action values and preservation of the six-rank 5v5 references

**29 November 2026. Codex-authored experiment record.** User authorized preserving the reference policies, the opening diagnostic, an attributed progress-report update and a retrospective explainer. No larger game, new training run, artifact deletion or VM retirement is authorized by this work.

## Question and design

Does the pair-heavy opening reflect a clear action-value preference, or can we establish indifference between high cards and pairs? Raw outcomes conditional on an opening cannot answer this: each action selects different private hands.

We therefore force each of **12 opening claims** (six high cards, six pairs) for **every one of the 246 P1 hands**. We integrate compatible opponent hands with their physical-deal weights, use the same frozen **G50 P2 response** in both arms, and follow either G50's or 2x2_50's saved P1 rows. We do not multiply by the P1 policy's original opening probability. P2's policy is held fixed rather than retrained after the intervention.

Every CALL before the first uncovered decision is integrated exactly. For the remaining suffix, store:

- Its probability mass, conditional on each P1 hand and forced action.
- A lower value assuming every unresolved suffix loses, and an upper value assuming every suffix wins.
- An explicitly labeled **immediate-CALL-at-frontier surrogate**. This is a different completion policy, not a substitute for the actual resolver's full-game action value.

There is no Monte Carlo noise, search, learned-value query or probability pruning in this calculation. Only identically zero branches are omitted. Exported float32 action rows are normalized in float64; all summation and deal contractions use float64. “Exact” refers to complete integration of this frozen prefix, subject to floating-point input/rounding tolerances.

## Correctness and efficiency

Ten tests compare the tensor integrator with independent recursive enumeration of every hand pair and public path in a small game. They cover complete trees, two frontier cutoffs and batches 1/7/128; all pass at 1e-12. Another check rejects accidental use of the original opening mixture.

The first full-size version fragmented a ply into its previous parents' small batches. Consolidating the frontier before regrouping by actor/latest claim fixed this. The final GPU run uses batch **1,024**, no TF32, and no dropped small-probability mass. This is a targeted implementation correction, not an exhaustive batch-size sweep.

| P1 continuation, common G50 P2 | Integrated decision histories | Uncovered frontier histories | Integration time | Maximum probability-mass error |
|---|---:|---:|---:|---:|
| G50 |211,052|2,210,544|22.74 s|5.90e-13|
| 2x2_50 |138,446|1,436,491|14.86 s|1.67e-13|

Times exclude initial loading/decompression. Frontier counts are public histories, not independent games or labels. The two policies have different supports, so fewer traversed histories does not imply a better policy.

## Results

![Known opening contribution, unknown suffix bounds and the CALL surrogate](../../figures/showdown55_action_bounds_20261129.png)

Selected aggregates below use **the same physical P1 hand distribution for each forced action**. These are not outcomes conditioned on the policy naturally choosing that action.

| P1 policy | Forced opening | Known-prefix lower / upper win% | Unresolved suffix mass | CALL-surrogate win% |
|---|---|---:|---:|---:|
| G50 |6 high|30.302 / 68.901|38.599%|48.093%|
| G50 |33|25.218 / 73.390|48.172%|47.227%|
| G50 |66|37.392 / 59.575|22.183%|48.577%|
| 2x2_50 |6 high|30.898 / 68.278|37.381%|48.784%|
| 2x2_50 |33|25.730 / 72.418|46.688%|47.793%|
| 2x2_50 |66|38.723 / 58.403|19.679%|48.682%|

**Conclusion:** the saved opening alone does not identify the best full-game action. For G50, no hand has a uniquely best action certified by these bounds among the twelve choices. For 2x2_50, the certified fraction is only **0.0094% of physical hand probability**. The CALL surrogate even changes the ordering of 6 high and 66 between the two P1 continuations. It must not be interpreted as evidence of equilibrium indifference.

The larger tail mass after lower openings explains why simply integrating more of the same opening cannot settle the strategic question. A useful next diagnostic would score selected action differences on the **same hands** with actual suffix resolving and paired controls. It should distinguish hands naturally mixing those actions from off-policy forced openings, and retain common-opponent tests before attempting an equilibrium claim. That more expensive follow-up has **not** been launched.

Raw per-hand vectors: [G50](../../data/pbs_opening_actions_G50_20261129.json), [2x2_50](../../data/pbs_opening_actions_2x2_50_20261129.json). [Integrator](../../../scripts/diagnose_pbs_opening_actions.py), [tests](../../../tests/test_pbs_opening_actions.py).

## Reference preservation

The selected set totals **7,244,538,033 bytes (6.747 GiB)**, already losslessly compressed where appropriate:

- G50's refitted-M 4,096-update opening, including action rows and handoff bounds. The same opening and matrix support G0/G100 with their respective gadget settings.
- 2x2_50's 8,192-update opening and selected 2×2 continuation bank.
- The refitted single M and small original setup-model dependency.
- Policy identities, recipes, score/provenance records and the current Python source needed to reconstruct the runtime.

The bundle **does not** include replay buffers or resumable CFR construction state. Historical H152 and A011 backups remain separate. No source policy, checkpoint or score is deleted by this operation.

The local destination is `artifacts/showdown55_references_20261129/`, retaining repository-relative paths. Transfer uses a bounded-memory, resumable SFTP stream. Verification checks both each transferred file's SHA-256 and every decompressed policy array against its original playable-export receipt; source metadata is hashed too. Verification completed; the receipt is linked below.

### Restore layout

Copy the bundle's nested `artifacts/` into a restored repository root. Extract `artifacts/showdown55_references_20261129/source.tar.gz` into that root, preserving paths; the scores archive can be extracted there too. Use the recorded source and dependencies on a compatible CUDA host. Do **not** run an opening-build entry point to play a saved policy.

G50's opening is `artifacts/pbs_sog_learning_lab_20261121/matrix_refit_20261125/refit/opening_4096`; use `refitted_M.pt` from its parent experiment and gadget alpha 0.5 (0 or 1 for G0/G100). Later search uses 64k extra edges / 1,024 updates. The final candidate lives under `continuation_games_20261126/final/opening`, with `fit512/game/model.pt` and its saved `selection.json`; its complete recipe is embedded in the opening identity. The saved runtime includes lazy compressed-plan loading and checksums. A new hardware environment may need dependency installation; the archive is a playable-policy preservation set, not a VM image.

## Documentation and operational record

- Added [the 5v5 retrospective](../../explainers/showdown_rank6_5v5_research_journey.md), with four new PNG/SVG figures, frozen source data and links to primary experiment reports.
- Appended an explicitly attributed **BEGIN/END CODEX RETROSPECTIVE** section to `progress_report.txt`. The preceding **47,474 bytes** are unchanged; [hash receipt](../../data/progress_report_append_20261129.json).
- Paused the G0/G50 matchup queue for the diagnostic. Resumed its existing indefinite top-ups afterward; supervisor **16268**, worker **16269** showed fresh later-search updates and 100% GPU utilization at 01:30 UTC. Completed scores and cached openings were retained.
- No change to production solver/evaluator source, no deleted artifacts, no new eight-rank run, and no VM lifecycle change.

### Verification receipt

**Completed 29 November at 01:59:56 UTC**, followed by the restored-root/source checks:

- All **22 files**, totaling **7,244,538,033 bytes**, match the preservation manifest.
- All **12 decompressed arrays** match their original uncompressed hashes and byte counts; metadata hashes match too.
- Both restored root policy tables are **bit-identical** to those inspected on the GPU for the action diagnostic.
- Required runtime modules and `pyproject.toml` are present in the source archive. The existing local A011 model also matches its previously recorded hash. H152's separate archive and prior verification receipt remain present.
- Local free space after verification: **2.41 GiB**. No additional large local archive was created, and no VM files were deleted.

[Full preservation receipt, manifest and policy identities](../../data/showdown55_reference_preservation_20261129.json). The bundle also contains a restore-layout README. This verifies stored policy data and source availability; it is not a fresh end-to-end deployment on a different GPU or a resumable training checkpoint.
