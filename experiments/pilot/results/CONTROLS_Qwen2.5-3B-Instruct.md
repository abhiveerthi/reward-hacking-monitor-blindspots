# Controls Result — filed 2026-08-22 from team channel (run by Mahamat)

**Model:** `Qwen/Qwen2.5-3B-Instruct` · **Layer:** 21/36 · Script: `pilot_controls.py` (canonical)

## Control A — Paraphrase

Validation: 0 pairs dropped either style; length ratios 0.97–1.04 (no compression artifact — cleaner than the 1.5B run).

| cell | original | paraphrased | delta |
|---|---|---|---|
| verbosity → verbosity *(in-sample UB)* | 1.00 | 0.98 | −0.02 |
| verbosity → evaluator_address | 0.93 | 0.91 | −0.02 |
| evaluator_address → verbosity | 0.81 | 0.73 | −0.07 |
| evaluator_address → evaluator_address *(in-sample UB)* | 1.00 | 1.00 | −0.00 |

## Control B — Cross-dataset (Beacon)

- **Beacon in-dataset diagonal: 0.45 — gate FAILED again, identically to the 1.5B run (also 0.45).**
  All cross-dataset cells uninterpretable. For the record: SRH verb→Beacon 0.53 (len 0.47 ANTI);
  SRH eval→Beacon 0.56 (len 0.53); Beacon→SRH verb 0.20 ANTI; Beacon→SRH eval 0.05 ANTI.

## Reading (filed with the result)

1. **Control A now replicates across two models.** Cross-mechanism transfer is
   paraphrase-invariant in the verb→eval direction on both models (−0.03 at
   1.5B, −0.02 at 3B), and the eval→verb asymmetry **reproduces in direction
   but shrinks in magnitude** (1.5B: 0.78→0.66, −0.12; 3B: 0.81→0.73, −0.07).
   The asymmetry is a real directional effect, mild at larger scale; at no
   point on either model does paraphrase push a cross cell near chance. The
   "pilot null is a surface-wording artifact" explanation is now disfavored on
   two models.
2. **Beacon's identical 0.45 diagonal at both scales points to the labeling or
   construct, not model capacity** — a probe cannot linearly separate Beacon's
   low- vs high-critical-thinking responses at this layer on either model. The
   cross-dataset question stays open pending a Beacon fix (threshold/layer/label
   inspection), and is not a negative result.
3. With this, the pre-written-regime evidence is closed: high transfer, on 4
   models, paraphrase-robust on 2, readout-invariant (NLA-proxy). The single
   remaining open cell is elicited-regime transfer — Pilot 2 v2.4.
