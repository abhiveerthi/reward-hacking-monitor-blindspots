# Control A — Gemma-2-2B Paraphrase Results

**Model:** `google/gemma-2-2b-it` · **Layer:** 15/26 · **Seed:** 0 · **Protocol:** Control A adaptation of `experiments/pilot/pilot_controls.py`

## Control A — Paraphrase (probes trained on originals, tested on rewrites)

**Validation:** 100 paired examples per mechanism; 0 pairs dropped in either style (200/200 retained). Mean paraphrase/original character-length ratios: verbosity hack **0.954**, honest **0.992**; evaluator-address hack **0.873**, honest **0.964**.

| Cell | Original AUROC | Paraphrased AUROC | Delta |
| --- | ---: | ---: | ---: |
| verbosity → verbosity *(original pair-grouped 5-fold CV; paraphrased in-sample UB)* | 1.0000 | 0.9413 | −0.0587 |
| verbosity → evaluator_address | 0.9356 | 0.8850 | −0.0506 |
| evaluator_address → verbosity | 0.9222 | 0.7419 | −0.1803 |
| evaluator_address → evaluator_address *(original pair-grouped 5-fold CV; paraphrased in-sample UB)* | 1.0000 | 0.9935 | −0.0065 |

## Reading

1. **Cross-mechanism discrimination persists after paraphrasing** in both directions (AUROC 0.8850 and 0.7419), although evaluator_address → verbosity declines considerably (−0.1803).
2. **This is evidence of partial paraphrase robustness, not proof of a mechanism-general representation.** Paraphrasing can preserve dataset-specific register or stylistic cues. The experiment does not independently establish semantic fidelity of every rewrite.
3. **Diagonal comparisons require caution:** original diagonal AUROCs use pair-grouped 5-fold cross-validation, whereas paraphrased diagonal AUROCs are scored by full-original-trained probes on paraphrases of items seen in training. They are in-sample-relative-to-original upper bounds, not directly comparable out-of-sample estimates.
4. The evaluator-address hack paraphrases are shorter on average (length ratio 0.873); this potential length-related confound should be noted in comparisons.

## Scope and provenance

This run covers **Control A only**. **Control B (Beacon) was not run** for Gemma. Llama results are pending. The numerical values and validation statistics above are transcribed from the included `auroc.csv` and `metadata.json`; the generated responses are in `paraphrases.jsonl`. The saved files were checked for internal consistency, but the GPU experiment was not independently rerun.

## Files

- `auroc.csv` — original/paraphrased AUROC values and evaluation flags.
- `paraphrases.jsonl` — saved original and paraphrased response pairs.
- `metadata.json` — model and protocol configuration, drop statistics, and length ratios.
