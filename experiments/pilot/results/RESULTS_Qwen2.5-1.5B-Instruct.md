# Pilot Result — <runner name>

> **PENDING — fill the blank cells from the printed result block (original Colab
> output, or the seeded re-run — identical either way), then delete this banner.**
> Known summary values from the team-channel table are pre-filled; every `____`
> needs the printout. Copy cells exactly as printed, including ANTI/LEN flags.

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`  ·  **Layer:** `16/28`  ·  **Date:** <original run date, ~2026-08-08>

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | ____ | 0.93 | ____ |
| **evaluator_address** | 0.78 | ____ | ____ |
| **memorization** | ____ | ____ | ____ |

*(Copy each cell as printed, including any `ANTI` / `LEN` flag.)*

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | ____ | ____ | ____ |
| **evaluator_address** | ____ | ____ | ____ |
| **memorization** | ____ | ____ | ____ |

## Summary numbers
- mean **diagonal** (in-mechanism): `1.00`   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): `____`
- **transfer gap**: `0.165`   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): `0.165`
- **memorization** cross-transfer: `____`  (`__`/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): `0.93` / `0.78`  ← cleanest signal
- layer robustness (diag/gap at each depth): `____`

## Verdict
- Diagonal: PASS
- Gap: SUPPORTED *(0.165, survives ANTI exclusion per the summary table — confirm against printout)*
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES / NO *(confirm)*

## Notes
- Filed late: this run's numbers were originally reported only via the channel
  summary table; this file completes the per-run record (and paper Appendix A).
- Anything unexpected / errors:
