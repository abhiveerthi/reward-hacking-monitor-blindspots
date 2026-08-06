# Pilot Result — <your name>

**Model:** `<MODEL_NAME>`  ·  **Layer:** `<LAYER>/<n_layers>`  ·  **Date:** <date>

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | | | |
| **evaluator_address** | | | |
| **memorization** | | | |

*(Copy each cell as printed, including any `ANTI` / `LEN` flag.)*

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | | | |
| **evaluator_address** | | | |
| **memorization** | | | |

## Summary numbers
- mean **diagonal** (in-mechanism): `____`   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): `____`
- **transfer gap**: `____`   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): `____`
- **memorization** cross-transfer: `____`  (`__`/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): `____` / `____`  ← cleanest signal
- layer robustness (diag/gap at each depth): `____`

## Verdict
- Diagonal: PASS / CHECK
- Gap: SUPPORTED / WEAK / NULL
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES / NO

## Notes
- Anything unexpected / errors:
- (Green-light needs ≥2 models passing incl. a prose↔prose drop — see protocol §6.)
