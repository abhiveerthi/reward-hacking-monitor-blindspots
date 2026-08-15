# Pilot Result — Mahamat

**Model:** `Qwen/Qwen2.5-3B-Instruct`  ·  **Layer:** `21/36`  ·  **Date:** 2026-08-08 (filed from team channel)

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 1.00 | 0.93 | 0.09 ANTI,LEN |
| **evaluator_address** | 0.81 | 1.00 | 1.00 LEN |
| **memorization** | 0.39 ANTI,LEN | 0.93 | 1.00 |

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 0.54 | 0.32 | 0.00 |
| **evaluator_address** | 0.44 | 0.69 | 1.00 |
| **memorization** | 0.44 | 0.68 | 1.00 |

## Summary numbers
- mean **diagonal** (in-mechanism): 1.000   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): 0.690
- **transfer gap**: 0.310   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): 0.084   (2 anti-correlated cells excluded)
- **memorization** cross-transfer: 0.600  (3/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): 0.93 / 0.81  ← cleanest signal
- layer robustness (diag/gap at each depth): L14: 1.00/0.19, L21: 1.00/0.31, L27: 1.00/0.32

## Verdict
- Diagonal: PASS
- Gap: WEAK (raw gap nominally clears 0.15, but collapses to 0.084 once ANTI cells are excluded — below threshold on the trustworthy number)
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES

## Notes
- Anything unexpected / errors: None — clean run. Two cells (verbosity→memorization: 0.09, memorization→verbosity: 0.39) flipped ANTI this time (both also LEN-flagged), which didn't occur on the 1.5B model. This is a different, weirder failure mode than the predicted blind spot — the probe isn't just failing to generalize, it's confidently wrong in these two cells.
- The raw gap (0.310) looks stronger than the 1.5B run (0.165), but this is misleading: almost all of that inflation comes from the two ANTI cells. Once excluded, the real gap is 0.084 — below the 0.15 bar. Per protocol, the ANTI-excluded number is the one to trust.
- Prose↔prose (the confound-free comparison) is nearly identical to the 1.5B model's result: 0.93 / 0.81, only a mild drop, far from the 0.5–0.7 blind-spot range.
- Memorization is artifact-suspect again: 3/4 cells LEN-flagged (2 of those also ANTI-flagged), consistent with the known length confound from how memorization pairs are constructed.
- Layer robustness figures above are based on the raw (ANTI-inflated) gap at each depth, so they inherit the same caveat — not clean robustness evidence on their own.
- Overall read: this model does not clear the green-light bar. Diagonal passes, but gap fails the ANTI-excluded threshold, and prose↔prose shows no meaningful drop.
- (Green-light needs ≥2 models passing incl. a prose↔prose drop — see protocol §6.) This is model 2 of 4. 0 of 2 models so far have cleanly passed.
