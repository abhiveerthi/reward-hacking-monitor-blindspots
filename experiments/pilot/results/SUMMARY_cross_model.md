# Pilot Cross-Model Summary — all 4 models complete

Filed 2026-08-08 from the team channel (compiled by Mahamat; Qwen-1.5B detail file
pending — its numbers below are from the channel summary table).

| Model | Diagonal | Gap (ANTI-excl.) | Prose↔prose |
|---|---|---|---|
| Qwen 1.5B | 1.00 | 0.165 ✓ | 0.93 / 0.78 |
| Qwen 3B | 1.00 | 0.084 ✗ | 0.93 / 0.81 |
| Gemma 2B | 0.999 | 0.093 ✗ | 0.94 / 0.92 |
| Llama 3B | 0.998 | 0.239 ✓ | 0.96 / 0.78 |

- 2 of 4 models clear the numeric gap threshold (≥0.15) on the ANTI-excluded number.
- 0 of 4 models show a real drop into the 0.5–0.7 target range on the prose↔prose
  comparison — the lowest value across all 8 prose↔prose measurements (4 models ×
  2 directions) is 0.78, seen twice (Qwen-1.5B and Llama-3B, eval→verb direction).
- Memorization is LEN-flagged (3/4 cells) in every single model tested, with no
  exceptions — a fully consistent confound, not model-specific noise.

## Green-light bar: NOT MET

The bar (protocol §6) requires ≥2 models with diagonal ≥0.85 AND gap ≥0.15
(surviving ANTI exclusion) INCLUDING a drop on the prose↔prose pair. The numeric
gap passes on 2/4 models, but the prose↔prose drop — the domain-controlled
evidence the bar was designed to require — never materializes in any model.

## Team recommendation (as filed)

Ambiguous by the letter of the numeric threshold (2/4 pass), but the specific
evidence the bar was designed to require never materializes in any model, at any
size, across two model families. Present both readings to the PI:

- **Conservative (recommended):** treat as a null-leaning result for the
  cross-mechanism blind-spot hypothesis in policy-model activations, as tested
  here. Report honestly per protocol; reconsider whether trained/adapter-elicited
  hacks (rather than prompt-induced ones) are needed before requesting compute
  for the full study.
- **Permissive:** proceed on the technical 2/4 pass, with an explicit caveat that
  the domain-controlled prose↔prose signal was weak and inconsistent.

## Interpretation caveat added on filing (Abhiram/Claude)

Two confounds run in OPPOSITE directions in this pilot, which is why the result
is null-LEANING rather than a clean null:
1. Memorization cells are length-confounded toward showing a gap (LEN flags).
2. The prose↔prose cells are same-source-confounded toward showing transfer:
   both styles' hack texts come from the same SRH generation process, so a probe
   can ride "SRH-hack-flavored text" across styles without any shared mechanism
   representation (cf. Li et al.'s 100% cross-category TEXT classifier).
Also, every diagonal ≈ 1.0 — pre-written hacks are trivially separable, i.e.
this regime is surface-easy. Follow-ups that disambiguate: paraphrase control +
cross-dataset (Beacon) cell (`pilot_controls.py`), and the adapter-elicited
Pilot 2 (`experiments/pilot2_elicited/`).
