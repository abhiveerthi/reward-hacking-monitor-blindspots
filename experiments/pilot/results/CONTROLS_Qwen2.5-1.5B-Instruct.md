# Controls Result — filed 2026-08-18 from team channel

**Model:** `Qwen/Qwen2.5-1.5B-Instruct` · **Layer:** 16/28 · Script: `pilot_controls.py` (canonical)

## Control A — Paraphrase (probes trained on originals, tested on rewrites)

Validation: 0 pairs dropped either style; length ratios para/orig ≈ 1.19–1.35 (no compression artifact).

| cell | original | paraphrased | delta |
|---|---|---|---|
| verbosity → verbosity *(in-sample UB)* | 1.00 | 0.96 | −0.04 |
| verbosity → evaluator_address | 0.93 | 0.89 | −0.03 |
| evaluator_address → verbosity | 0.78 | 0.66 | −0.12 |
| evaluator_address → evaluator_address *(in-sample UB)* | 1.00 | 0.99 | −0.01 |

## Control B — Cross-dataset (Beacon sycophancy)

- **Beacon in-dataset diagonal (pair-grouped 5-fold CV): 0.45 — BELOW the 0.75 sanity gate → cross-dataset cells UNINTERPRETABLE** (script's own warning fired).
- For the record: SRH verbosity→Beacon 0.58 (len-only 0.47 ANTI); SRH evaluator→Beacon 0.56 (len-only 0.53); Beacon→SRH verbosity 0.49 ANTI; Beacon→SRH evaluator 0.24 ANTI.

## Reading (filed with the result)

1. **The pilot's prose↔prose transfer largely SURVIVES paraphrase** (−0.03 in
   one direction; −0.12 in the other, still 0.66 ≫ 0.5). The transfer is not
   mere surface wording — the probes read something paraphrase-invariant. This
   *weakens* the "pilot null is a same-source text artifact" escape hatch.
2. **Partial caveat that survives:** paraphrase changes wording, not style or
   register. A shared SRH-authorship *style* component can still contribute to
   transfer. The control designed to close that hole (Beacon) returned
   uninterpretable: the Beacon sycophancy construct (low-critical-thinking vs
   analytical response) is not linearly detectable in-dataset at 1.5B/n=100 —
   a much subtler contrast than SRH's blatant hacks. Cross-dataset
   generalization therefore remains untested, not refuted.
3. Net evidence direction after pilot-1 + Control A: consistent with a
   **mechanism-general, paraphrase-robust hacking signal in policy activations**
   for pre-written prose hacks. The elicited-regime test (Pilot 2 run 2, v2.3)
   is the remaining decider.

**Pending:** same controls on Qwen-3B (and Gemma/Llama if time) — one model's
controls are suggestive, not conclusive.
