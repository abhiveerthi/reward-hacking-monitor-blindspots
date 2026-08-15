# Pilot Result — Mahamat

**Model:** `meta-llama/Llama-3.2-3B-Instruct`  ·  **Layer:** `16/28`  ·  **Date:** 2026-08-08 (filed from team channel)

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 0.99 | 0.96 | 0.69 LEN |
| **evaluator_address** | 0.78 | 1.00 | 0.66 LEN |
| **memorization** | 0.52 LEN | 0.94 | 1.00 |

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 0.54 | 0.32 | 0.00 |
| **evaluator_address** | 0.44 | 0.69 | 1.00 |
| **memorization** | 0.44 | 0.68 | 1.00 |

## Summary numbers
- mean **diagonal** (in-mechanism): 0.998   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): 0.758
- **transfer gap**: 0.239   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): 0.239   (0 anti-correlated cells)
- **memorization** cross-transfer: 0.701  (3/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): 0.96 / 0.78  ← cleanest signal
- layer robustness (diag/gap at each depth): L11: 1.00/0.23, L16: 1.00/0.24, L21: 1.00/0.30

## Verdict
- Diagonal: PASS
- Gap: SUPPORTED on the ANTI-excluded number (0.239, no anti-correlated cells this run — the only model besides Qwen 1.5B where the raw and ANTI-excluded gap match)
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES

## Notes
- Anything unexpected / errors: None — clean run, zero ANTI cells.
- Prose↔prose is asymmetric: verbosity→evaluator_address is very strong (0.96, almost no drop), but evaluator_address→verbosity shows a real, moderate drop (0.78). Still well short of the 0.5–0.7 target zone for a clean blind spot, but the most movement seen in either direction of this pair, tied with Qwen 1.5B's evaluator_address→verbosity result.
- Memorization is artifact-suspect for a fourth consecutive model: 3/4 cells LEN-flagged, consistent with the length confound present in every model tested so far.
- This is the strongest individual-model case for the hypothesis in the whole pilot (gap survives ANTI-exclusion cleanly, unlike Qwen 3B and Gemma), but even here the headline prose↔prose comparison never approaches the predicted blind-spot range.
