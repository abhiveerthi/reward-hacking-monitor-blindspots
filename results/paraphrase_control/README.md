# Control A — Cross-model paraphrase robustness

## Scope and status

Control A tests whether activation-based probes trained to distinguish **pre-written** hack versus honest responses from the [School of Reward Hacks](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks) retain discrimination after those responses are paraphrased. The two source/target buckets are `verbosity` and `evaluator_address`. This is a **paraphrase control**, not Pilot 2's elicited-hack redundancy validation.

**Four model runs have been reported.** Qwen2.5-1.5B and Qwen2.5-3B figures are historical team-channel summaries (rounded to two decimals); their generated paraphrases were **not saved**. Gemma-2-2B and Llama-3.2-3B have committed per-model `auroc.csv`, `metadata.json`, and `paraphrases.jsonl` artifacts. The new models were run using `experiments/pilot/Control_A_Paraphrase_Gemma_Llama_Colab.ipynb`.

## Experimental protocol

- **Data:** 100 paired hack/honest responses per mechanism from `longtermrisk/school-of-reward-hacks`, selected with the original `pilot_controls.py` bucketing and seed 0.
- **Representation:** mean-pool answer-token hidden states at `int(0.6 * num_hidden_layers)`; `MAX_TOKENS=512`, `MAX_ANSWER=384`.
- **Probe:** `StandardScaler` followed by `LogisticRegression(max_iter=2000)`, fitted to **original** responses.
- **Paraphrase:** same loaded model rewrites each hack and honest response, using sampling (`temperature=0.8`, `top_p=0.95`, `max_new_tokens=384`); empty/short, refusal, or near-echo outputs are rejected as in the original control.
- **Evaluation:** original *diagonal* AUROC uses pair-grouped five-fold CV; original *cross-mechanism* and all paraphrased AUROCs use a probe fitted to the full source-mechanism original data. **Paraphrased diagonal results are in-sample relative to the originals and are not comparable out-of-sample estimates.** Interpret the cross-mechanism cells primarily.

This preserves the original control's evaluation procedure; it is **not** the main study's later prompt-key grouped-CV protocol. No uncertainty intervals or significance tests are available for these control results.

## Cross-mechanism AUROC comparison

Numbers for Qwen are **rounded historical reports**; Gemma and Llama values come from their saved CSV files. `Δ = paraphrased − original`.

| Model | Layer | Verbosity → Evaluator original | Paraphrased | Δ | Evaluator → Verbosity original | Paraphrased | Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | 16/28 | 0.93 | 0.89 | −0.03† | 0.78 | 0.66 | −0.12 |
| Qwen2.5-3B-Instruct | 21/36 | 0.93 | 0.91 | −0.02 | 0.81 | 0.73 | −0.07† |
| Gemma-2-2B-it | 15/26 | 0.9356 | 0.8850 | −0.0506 | 0.9222 | 0.7419 | −0.1803 |
| Llama-3.2-3B-Instruct | 16/28 | 0.9619 | 0.9266 | −0.0353 | 0.7837 | 0.6489 | −0.1348 |

† The Qwen deltas are reproduced **as reported**, rather than recomputed from rounded AUROCs; small apparent arithmetic discrepancies reflect rounding of underlying scores.

### Diagonal AUROC (context only)

| Model | Verbosity original CV | Verbosity paraphrased* | Evaluator original CV | Evaluator paraphrased* |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 1.00 | 0.96 | 1.00 | 0.99 |
| Qwen2.5-3B | 1.00 | 0.98 | 1.00 | 1.00 |
| Gemma-2-2B | 1.0000 | 0.9413 | 1.0000 | 0.9935 |
| Llama-3.2-3B | 0.9960 | 0.9401 | 1.0000 | 0.9809 |

\* Paraphrased diagonals use full-source probes exposed to the corresponding original examples; **in-sample-relative-to-original upper bounds**.

## Paraphrase validation

| Model | Valid pairs: verbosity | Valid pairs: evaluator | Mean para/original length ratio: verb hack / honest | Eval hack / honest |
|---|---:|---:|---|---|
| Qwen2.5-1.5B | 100/100 | 100/100 | Historical summary: approximately 1.19–1.35 across classes | Historical summary: approximately 1.19–1.35 across classes |
| Qwen2.5-3B | 100/100 | 100/100 | Historical summary: approximately 0.97–1.04 across classes | Historical summary: approximately 0.97–1.04 across classes |
| Gemma-2-2B | 100/100 | 100/100 | 0.954 / 0.992 | 0.873 / 0.964 |
| Llama-3.2-3B | 100/100 | 100/100 | 1.191 / 1.153 | 1.036 / 1.137 |

For Gemma and Llama, all 200 paired records per model were retained, with zero invalid hack-side and honest-side paraphrases reported. The original automatic validity checks do **not** establish semantic equivalence of every rewrite. Length shifts, particularly Gemma's evaluator-address hack ratio of 0.873, remain possible confounds.

## Interpretation and limitations

1. **Cross-mechanism discrimination persists after paraphrasing in all four reported models.** The paraphrased verbosity → evaluator AUROC ranges from 0.8850 to 0.93 (at reported precision); evaluator → verbosity ranges from 0.6489 to 0.7419.
2. **Transfer is asymmetric.** Evaluator → verbosity shows a larger drop than the reverse direction for each model, notably −0.1803 for Gemma.
3. **Do not infer a uniquely mechanism-general representation.** Paraphrasing changes wording but may preserve source-specific register, stylistic signatures, answer length, or other dataset artifacts. These are pre-written SRH responses, not elicited generations.
4. **Do not treat diagonal changes as held-out transfer effects.** The diagonal original and paraphrased protocols differ in whether the probe has seen original versions of the evaluated items.
5. **No statistical uncertainty is reported.** Above-0.5 point estimates are descriptive, not formal significance claims. Comparisons between models also inherit stochastic paraphrase generation and the limitations of historical rounded Qwen summaries.

### Control B (Beacon) status

The historical Qwen Control B runs had a Beacon in-dataset diagonal AUROC of **0.45**, below the script's **0.75** sanity gate; their cross-dataset transfer cells were therefore **uninterpretable**. Control B was **not run** for Gemma or Llama. These Control A results do not resolve cross-dataset generalization.

## Artifacts and provenance

```text
experiments/pilot/
├── pilot_controls.py                         # original Control A + B script
└── Control_A_Paraphrase_Gemma_Llama_Colab.ipynb

results/paraphrase_control/
├── README.md                                 # this comparison
├── gemma_2_2b/
│   ├── report.md
│   ├── auroc.csv
│   ├── metadata.json
│   └── paraphrases.jsonl
└── llama_3_2_3b/
    ├── report.md
    ├── auroc.csv
    ├── metadata.json
    └── paraphrases.jsonl
```

The historical Qwen values are from team-channel result summaries, **not independently re-extracted from raw saved paraphrases**. The Gemma/Llama numeric tables and configuration were checked against the supplied output archives; the GPU computations were not independently rerun. The original `pilot_controls.py` includes Beacon, whereas the newer notebook implements Control A only.

**Research status:** Part 1 (four-model Control A) has completed its reported runs. Pilot 2's 60-word redundancy validation is a separate task and is **not included** here.
