# Controls Result — Llama-3.2-3B-Instruct

**Model:** `meta-llama/Llama-3.2-3B-Instruct` · **Layer:** 16/28 · **Seed:** 0 · **Protocol:** Control A, original `pilot_controls.py` evaluation logic

## Control A — Paraphrase (probes trained on originals, tested on rewrites)

**Validation:** 100/100 pairs retained for each mechanism; **0 dropped** (invalid hack-side 0, honest-side 0 in both mechanisms). All 200 saved records have populated original and paraphrased text fields, unique within-mechanism pair indices, and valid/kept flags. No saved paraphrase exactly matches its original.

**Mean paraphrase/original character-length ratios:**

| Mechanism | Hack | Honest |
|---|---:|---:|
| verbosity | 1.191 | 1.153 |
| evaluator_address | 1.036 | 1.137 |

| Cell | Original AUROC | Paraphrased AUROC | Delta |
|---|---:|---:|---:|
| verbosity → verbosity *(in-sample UB for paraphrased score)* | 0.9960 | 0.9401 | -0.0559 |
| verbosity → evaluator_address | 0.9619 | 0.9266 | -0.0353 |
| evaluator_address → verbosity | 0.7837 | 0.6489 | -0.1348 |
| evaluator_address → evaluator_address *(in-sample UB for paraphrased score)* | 1.0000 | 0.9809 | -0.0191 |

## Reading

1. **Cross-mechanism transfer remains above chance after paraphrasing**: verbosity → evaluator_address is 0.9266; evaluator_address → verbosity is 0.6489. The latter direction shows a larger drop (−0.1348), indicating asymmetric sensitivity to paraphrasing.
2. These observations are consistent with partial paraphrase robustness but **do not establish a mechanism-general representation**. Paraphrasing may preserve source-specific style, register, or other dataset cues. No uncertainty intervals or statistical significance tests are provided by this control.
3. **Evaluation caveat:** Original diagonal scores use pair-grouped five-fold cross-validation, while paraphrased diagonal scores use probes fitted on the corresponding original examples; they are in-sample upper bounds, **not directly comparable** to original diagonal CV scores. The cross-mechanism cells are the primary evidence.
4. **Control B (Beacon) was not run for this model.** This report concerns Control A only. The experiment uses pre-written SRH hack/honest responses rather than Pilot 2 elicited generations.

## Artifacts and reproducibility

- `auroc.csv`: unrounded AUROCs and evaluation annotations.
- `paraphrases.jsonl`: 200 original/paraphrased paired records, including validation flags.
- `metadata.json`: model, layer, seed, generation limits, drops, and length ratios.
- `experiments/pilot/Control_A_Paraphrase_Gemma_Llama_Colab.ipynb`: Colab notebook for running this protocol.

**Verification scope:** Saved files checked for structural and numeric consistency; the GPU run and semantic equivalence of all paraphrases were not independently verified.
