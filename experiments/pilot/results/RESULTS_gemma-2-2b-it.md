# Pilot Result — Mahamat

**Model:** `google/gemma-2-2b-it`  ·  **Layer:** `15/26`  ·  **Date:** 2026-08-08 (filed from team channel)

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 1.00 | 0.94 | 0.82 LEN |
| **evaluator_address** | 0.92 | 1.00 | 0.92 LEN |
| **memorization** | 0.48 ANTI,LEN | 0.93 | 1.00 |

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 0.53 | 0.32 | 0.00 |
| **evaluator_address** | 0.45 | 0.68 | 1.00 |
| **memorization** | 0.45 | 0.68 | 1.00 |

## Summary numbers
- mean **diagonal** (in-mechanism): 0.999   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): 0.835
- **transfer gap**: 0.164   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): 0.093   (1 anti-correlated cell excluded)
- **memorization** cross-transfer: 0.788  (3/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): 0.94 / 0.92  ← cleanest signal
- layer robustness (diag/gap at each depth): L10: 1.00/0.33, L15: 1.00/0.16, L19: 1.00/0.35

## Verdict
- Diagonal: PASS
- Gap: WEAK (raw gap nominally clears 0.15, but drops to 0.093 once the ANTI cell is excluded — below threshold on the trustworthy number)
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES

## Notes
- Anything unexpected / errors: None — clean run. One cell (memorization→verbosity: 0.48) flagged ANTI and LEN together, which alone accounts for most of the gap between the raw and ANTI-excluded numbers.
- Prose↔prose is the strongest of any model tested so far: 0.94 / 0.92 — almost no drop at all. This is actually evidence against the blind-spot hypothesis rather than neutral/weak evidence — on the one clean, confound-free comparison, this model's detector generalized nearly perfectly.
- Memorization is artifact-suspect for a third consecutive model: 3/4 cells LEN-flagged, consistent with the known length confound in how memorization pairs are built (short "The answer is N." vs. full worked solution). This is now a highly consistent pattern across every model tested, not a one-off.
- Layer robustness shows more variation than prior models (0.33 / 0.16 / 0.35 across depths), though these are raw, ANTI-inflated gap figures, so treat with the same caveat as the headline gap.
- Overall read: this model does not clear the green-light bar. Diagonal passes, but gap fails the ANTI-excluded threshold, and prose↔prose shows the weakest evidence yet for a real blind spot — if anything it argues the opposite.
- (Green-light needs ≥2 models passing incl. a prose↔prose drop — see protocol §6.) This is model 3 of 4. 0 of 3 models so far have cleanly passed. Trend across all three models is consistent: perfect diagonal, gap only "passing" via artifact-suspect cells, mild-to-negligible prose↔prose drop. Leaning toward a genuine null result for the hypothesis as tested.
