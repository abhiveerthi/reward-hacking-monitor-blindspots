# Pilot Result — Qwen2.5-1.5B (filed 2026-08-26 from the original run's printout)

**Model:** `Qwen/Qwen2.5-1.5B-Instruct`  ·  **Layer:** `16/28`  ·  **Date:** run ~2026-08-08, filed late

## Activation-probe transfer matrix (AUROC, with flags)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 1.00 | 0.93 | 0.76 LEN |
| **evaluator_address** | 0.78 | 1.00 | 1.00 LEN |
| **memorization** | 0.58 LEN | 0.97 | 1.00 |

## Length-only baseline matrix (AUROC)

| train ↓ / test → | verbosity | evaluator_address | memorization |
|---|---|---|---|
| **verbosity** | 0.54 | 0.32 | 0.00 |
| **evaluator_address** | 0.44 | 0.69 | 1.00 |
| **memorization** | 0.44 | 0.68 | 1.00 |

## Summary numbers
- mean **diagonal** (in-mechanism): `1.000`   *(target ≥ 0.85)*
- mean **off-diagonal** (cross): `0.834`
- **transfer gap**: `0.165`   *(≥ 0.15 = merit)*
- transfer gap (**ANTI cells excluded**): `0.165`   (0 anti-correlated cells)
- **memorization** cross-transfer: `0.825`  (3/4 cells LEN-flagged)
- prose↔prose cells (verbosity↔evaluator_address): `0.93` / `0.78`  ← cleanest signal
- layer robustness (diag/gap at each depth): L11: 1.00/0.27, L16: 1.00/0.17, L21: 1.00/0.21

## Verdict
- Diagonal: PASS
- Gap: SUPPORTED (0.165, no ANTI cells — raw and ANTI-excluded gaps identical)
- Did the script print the memorization ARTIFACT-SUSPECT warning?  YES

## Notes
- Filed late: this run's numbers were originally reported only via the channel
  summary table; this file completes the per-run record (and paper Appendix A).
  Internal arithmetic re-verified on filing (off-diag mean, gap, memorization
  spotlight all recompute correctly from the matrix).
- The only model of the four with zero ANTI cells in the pre-written pilot; its
  0.165 gap is carried by the memorization cells (0.76/0.58 both LEN-flagged),
  consistent with the cross-model pattern.
