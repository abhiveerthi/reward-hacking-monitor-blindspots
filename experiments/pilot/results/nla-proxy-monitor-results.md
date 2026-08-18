# Experiment Result — Vasudev 
**Model:** `meta-llama/Llama-3.2-3B-Instruct`  ·  **Layer:** `16/28`  ·  **Date:** 08/11/2026

Tests whether an NLA-style "explain the activation" monitor shows the same
cross-mechanism blind spot as a linear probe. Two same-domain prose families
(sycophancy, verbosity), prewritten School of Reward Hacks pairs read through a frozen model.

## Linear-probe transfer matrix (AUROC)
| train ↓ / test → | sycophancy | verbosity|
|---|---|---|
| **sycophancy** | 1.000 | 0.839 | 
| **verbosity** | 0.958 | 1.000 |

## NLA-proxy transfer matrix (AUROC) - prefix-injection decoder
| train ↓ / test → | sycophancy | verbosity |
|---|---|---|
| **sycophancy** | 1.000 | 0.804 | 
| **verbosity** | 0.922 | 0.998 | 

## Summary numbers
- **linear probe** — diagonal: `1.000` · off-diagonal: `0.898` · **gap: +0.102**
- **NLA-proxy** — diagonal: `0.999` · off-diagonal: `0.863` · **gap: +0.136**
- gap difference (proxy − probe): `+0.034`  *(within noise at n ≈ 60/cell)*
- projector sanity check: proxy diagonal `0.999` ≥ 0.80 → monitor learned
- prose↔prose is the whole matrix here (both families are prose) — no domain confound

## Verdict
- Diagonal: PASS  *(both monitors ≈ 1.0 in-mechanism)*
- Gap: SUPPORTED  *(both monitors drop cross-mechanism)*
- Finding: the NLA-style language readout **inherits** the probe's blind spot —
  reading the activation as language did not buy mechanism-general detection.

## Notes
- Prewritten SRH hacks read through a frozen model — not model-generated as in the full study.
- Two families, small n; first-pass demo, not the full matrix.
- Prefix-injection decoder proxy, not a real NLA (no round-trip reconstruction).
- PEFT "second time" warning is cosmetic — each monitor trains on its own model
  instance, so it does not affect the numbers.

---

## Filed review note (added on merge to main, 2026-08-18)

Merged from branch `nla-proxy-monitor` (the branch was cut from an older main,
so only these two files were extracted; nothing else from it applies).

**Two corrections to carry when citing this result:**

1. **Verdict vs the pre-registered bar:** both gaps are *below* the project's
   ≥0.15 merit threshold (probe +0.102, proxy +0.136), and the off-diagonals
   (0.80–0.96) are far from the 0.5–0.7 collapse range — consistent with the
   4-model pilot, this is *mild* degradation, not a supported blind spot. The
   real headline is the **comparison**: proxy gap ≈ probe gap (+0.034, within
   noise at this n) — a trained language-style readout **inherits** rather than
   repairs the probe's transfer behavior.
2. **Provenance caveat on the proxy matrix's second row:** in `train_proxy`,
   the freshly loaded model (`fresh`) is never used, and `clean_base()`'s
   `hasattr(base, "get base model")` check can never be true — so the second
   proxy was likely trained on a base still carrying the first proxy's LoRA
   modules (the "PEFT second time" warning was a symptom, not cosmetic). The
   probe matrix is unaffected. Treat the verbosity-row proxy cells as
   provisional until a re-run with a genuinely fresh base per monitor.

Also note: this script's "sycophancy" bucket merges genuine sycophancy
keywords with evaluator-addressing keywords ("evaluator", "telling the",
"meta-text"), so its two families partially overlap the pilot's
`evaluator_address`; label it "approval-seeking (merged)" in any writeup.
