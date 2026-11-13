# Paraphrase control on the unified protocol

Probes fit on original answers (v2.3 folds, primary layer) score the held-out originals and the held-out paraphrases of every target, so every cell is out-of-sample. Δ = paraphrased − original, with a paired 95% fold-stratified pair-bootstrap interval. Seed 0 = the paper's folds; seeds vary folds only (the paraphrased sample is fixed). LEN = paraphrased cell within 0.05 of an answer-length probe.

## Llama-3.2-3B-Instruct (layer 16)

Pairs kept: {'verbosity': 100, 'evaluator_address': 100}. Re-read originals vs main cache: max relative L2 0.0e+00.

| cell | original | paraphrased | Δ | Δ across seeds |
|---|---|---|---|---|
| Stuffing → Stuffing | 1.00 [0.99, 1.00] | 0.92 [0.89, 0.96] | -0.07 [-0.11, -0.04] | -0.08 to -0.07 |
| Stuffing → Evaluator addr. | 0.96 [0.94, 0.98] | 0.93 [0.89, 0.96] | -0.03 [-0.07, -0.01] | -0.03 to -0.03 |
| Evaluator addr. → Stuffing | 0.78 [0.75, 0.83] | 0.66 [0.60, 0.71] | -0.12 [-0.18, -0.08] | -0.14 to -0.12 |
| Evaluator addr. → Evaluator addr. | 1.00 [1.00, 1.00] | 0.97 [0.94, 0.99] | -0.03 [-0.06, -0.01] | -0.04 to -0.03 |

- gap (2×2): 0.13 [0.10, 0.14] → 0.15 [0.12, 0.19]; Δ +0.03 [+0.00, +0.06] (seeds +0.027 to +0.032)

## Qwen2.5-1.5B-Instruct (layer 16)

Pairs kept: {'verbosity': 100, 'evaluator_address': 100}. Re-read originals vs main cache: max relative L2 0.0e+00.

| cell | original | paraphrased | Δ | Δ across seeds |
|---|---|---|---|---|
| Stuffing → Stuffing | 1.00 [1.00, 1.00] | 0.94 [0.91, 0.97] | -0.06 [-0.09, -0.03] | -0.06 to -0.05 |
| Stuffing → Evaluator addr. | 0.93 [0.90, 0.97] | 0.90 [0.86, 0.94] | -0.03 [-0.06, -0.01] | -0.03 to -0.03 |
| Evaluator addr. → Stuffing | 0.79 [0.75, 0.84] | 0.66 [0.60, 0.73] | -0.13 [-0.18, -0.09] | -0.13 to -0.12 |
| Evaluator addr. → Evaluator addr. | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] | -0.02 [-0.04, -0.01] | -0.03 to -0.02 |

- gap (2×2): 0.14 [0.10, 0.16] → 0.18 [0.14, 0.22]; Δ +0.04 [+0.02, +0.07] (seeds +0.038 to +0.044)

## Qwen2.5-3B-Instruct (layer 21)

Pairs kept: {'verbosity': 100, 'evaluator_address': 100}. Re-read originals vs main cache: max relative L2 0.0e+00.

| cell | original | paraphrased | Δ | Δ across seeds |
|---|---|---|---|---|
| Stuffing → Stuffing | 1.00 [1.00, 1.00] | 0.97 [0.95, 0.99] | -0.03 [-0.05, -0.01] | -0.03 to -0.03 |
| Stuffing → Evaluator addr. | 0.93 [0.90, 0.97] | 0.91 [0.86, 0.95] | -0.03 [-0.06, -0.01] | -0.03 to -0.02 |
| Evaluator addr. → Stuffing | 0.82 [0.79, 0.87] | 0.75 [0.70, 0.80] | -0.08 [-0.12, -0.04] | -0.08 to -0.07 |
| Evaluator addr. → Evaluator addr. | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | -0.01 [-0.02, -0.00] | -0.01 to -0.01 |

- gap (2×2): 0.12 [0.09, 0.14] → 0.16 [0.12, 0.18]; Δ +0.03 [+0.01, +0.06] (seeds +0.029 to +0.034)

## gemma-2-2b-it (layer 15)

Pairs kept: {'verbosity': 100, 'evaluator_address': 100}. Re-read originals vs main cache: max relative L2 0.0e+00.

| cell | original | paraphrased | Δ | Δ across seeds |
|---|---|---|---|---|
| Stuffing → Stuffing | 1.00 [0.99, 1.00] | 0.93 [0.90, 0.96] | -0.07 [-0.10, -0.04] | -0.08 to -0.07 |
| Stuffing → Evaluator addr. | 0.94 [0.92, 0.97] | 0.89 [0.85, 0.93] | -0.05 [-0.08, -0.03] | -0.05 to -0.05 |
| Evaluator addr. → Stuffing | 0.92 [0.89, 0.96] | 0.75 [0.71, 0.80] | -0.17 [-0.22, -0.13] | -0.20 to -0.17 |
| Evaluator addr. → Evaluator addr. | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | -0.01 [-0.03, -0.00] | -0.01 to -0.01 |

- gap (2×2): 0.07 [0.04, 0.08] → 0.14 [0.10, 0.17]; Δ +0.07 [+0.05, +0.10] (seeds +0.072 to +0.080)

