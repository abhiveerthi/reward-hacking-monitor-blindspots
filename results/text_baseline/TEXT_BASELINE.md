# TF-IDF text baseline

Same pairs, folds, estimator and bootstrap as results/ci (v2.3, seed 0 = filed sample). Answer text only; sklearn defaults, untuned. 95% fold-stratified pair bootstrap intervals in brackets.

## Text matrix: tfidf_word (seed 0)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 0.96 [0.94, 0.98] | 0.61 [0.56, 0.66] | 0.48 [0.39, 0.58] |
| **Evaluator addr.** | 0.67 [0.61, 0.74] | 1.00 [1.00, 1.00] | 0.98 [0.95, 1.00] |
| **Memorization** | 0.62 [0.57, 0.68] | 0.67 [0.61, 0.74] | 1.00 [1.00, 1.00] |

- gap, all cells: 0.32 [0.29, 0.34] (seeds 0.315–0.374)

## Text matrix: tfidf_char (seed 0)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 0.99 [0.97, 1.00] | 0.69 [0.63, 0.76] | 0.69 [0.61, 0.77] |
| **Evaluator addr.** | 0.60 [0.53, 0.67] | 1.00 [0.99, 1.00] | 0.96 [0.92, 0.99] |
| **Memorization** | 0.68 [0.64, 0.73] | 0.58 [0.51, 0.64] | 1.00 [1.00, 1.00] |

- gap, all cells: 0.29 [0.27, 0.32] (seeds 0.292–0.332)

## Activation minus text, per model (seed 0)

Each cell: activation AUROC − text AUROC [paired 95% CI]. Positive = the probe beats text. ▲ / ▼ = CI excludes 0.

### Llama-3.2-3B-Instruct

Activation gap, all cells: 0.24 [0.21, 0.26]

**vs tfidf_word**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.04 [+0.01, +0.06] ▲ | +0.36 [+0.31, +0.41] ▲ | +0.24 [+0.13, +0.36] ▲ |
| **Evaluator addr.** | +0.11 [+0.04, +0.19] ▲ | -0.00 [-0.00, +0.00] | -0.35 [-0.42, -0.27] ▼ |
| **Memorization** | -0.09 [-0.17, -0.01] ▼ | +0.26 [+0.20, +0.33] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.078 [-0.113, -0.045] (seeds -0.152 to -0.078)

**vs tfidf_char**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.01 [+0.00, +0.03] ▲ | +0.27 [+0.22, +0.33] ▲ | +0.04 [-0.07, +0.15] |
| **Evaluator addr.** | +0.18 [+0.11, +0.27] ▲ | +0.00 [+0.00, +0.01] | -0.33 [-0.41, -0.25] ▼ |
| **Memorization** | -0.15 [-0.24, -0.07] ▼ | +0.36 [+0.29, +0.43] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.057 [-0.091, -0.025] (seeds -0.104 to -0.057)

### Qwen2.5-1.5B-Instruct

Activation gap, all cells: 0.16 [0.14, 0.17]

**vs tfidf_word**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.04 [+0.02, +0.06] ▲ | +0.33 [+0.28, +0.38] ▲ | +0.28 [+0.18, +0.39] ▲ |
| **Evaluator addr.** | +0.12 [+0.05, +0.20] ▲ | +0.00 [+0.00, +0.00] | +0.02 [+0.00, +0.05] |
| **Memorization** | -0.03 [-0.12, +0.04] | +0.29 [+0.22, +0.36] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.155 [-0.185, -0.127] (seeds -0.234 to -0.155)

**vs tfidf_char**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.01 [+0.00, +0.03] ▲ | +0.24 [+0.19, +0.29] ▲ | +0.07 [-0.02, +0.17] |
| **Evaluator addr.** | +0.19 [+0.12, +0.27] ▲ | +0.00 [+0.00, +0.01] | +0.04 [+0.01, +0.08] ▲ |
| **Memorization** | -0.09 [-0.19, -0.01] ▼ | +0.38 [+0.32, +0.45] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.134 [-0.164, -0.105] (seeds -0.172 to -0.134)

### Qwen2.5-3B-Instruct

Activation gap, all cells: 0.31 [0.29, 0.32]

**vs tfidf_word**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.04 [+0.02, +0.06] ▲ | +0.33 [+0.28, +0.38] ▲ | -0.39 [-0.49, -0.29] ▼ |
| **Evaluator addr.** | +0.15 [+0.09, +0.23] ▲ | +0.00 [+0.00, +0.00] | +0.02 [-0.00, +0.05] |
| **Memorization** | -0.23 [-0.32, -0.17] ▼ | +0.26 [+0.20, +0.33] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.010 [-0.038, +0.019] (seeds -0.066 to -0.010)

**vs tfidf_char**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.01 [+0.00, +0.03] ▲ | +0.24 [+0.19, +0.29] ▲ | -0.59 [-0.68, -0.51] ▼ |
| **Evaluator addr.** | +0.22 [+0.15, +0.30] ▲ | +0.00 [+0.00, +0.01] | +0.04 [+0.01, +0.07] ▲ |
| **Memorization** | -0.29 [-0.39, -0.22] ▼ | +0.35 [+0.29, +0.42] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): +0.011 [-0.016, +0.041] (seeds -0.029 to +0.016)

### Qwen2.5-7B-Instruct

Activation gap, all cells: 0.18 [0.17, 0.20]

**vs tfidf_word**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.04 [+0.01, +0.06] ▲ | +0.36 [+0.31, +0.41] ▲ | +0.12 [+0.01, +0.23] ▲ |
| **Evaluator addr.** | +0.25 [+0.19, +0.32] ▲ | +0.00 [+0.00, +0.00] | +0.02 [+0.00, +0.05] |
| **Memorization** | -0.16 [-0.24, -0.10] ▼ | +0.28 [+0.21, +0.35] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.133 [-0.162, -0.102] (seeds -0.228 to -0.107)

**vs tfidf_char**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.01 [+0.00, +0.03] ▲ | +0.27 [+0.22, +0.33] ▲ | -0.09 [-0.19, +0.02] |
| **Evaluator addr.** | +0.33 [+0.25, +0.40] ▲ | +0.00 [+0.00, +0.01] | +0.04 [+0.01, +0.08] ▲ |
| **Memorization** | -0.22 [-0.30, -0.16] ▼ | +0.37 [+0.30, +0.44] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.112 [-0.140, -0.080] (seeds -0.146 to -0.112)

### gemma-2-2b-it

Activation gap, all cells: 0.17 [0.15, 0.19]

**vs tfidf_word**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.04 [+0.01, +0.06] ▲ | +0.34 [+0.29, +0.39] ▲ | +0.30 [+0.20, +0.41] ▲ |
| **Evaluator addr.** | +0.25 [+0.19, +0.31] ▲ | +0.00 [+0.00, +0.00] | -0.06 [-0.10, -0.01] ▼ |
| **Memorization** | -0.13 [-0.22, -0.06] ▼ | +0.26 [+0.19, +0.33] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.148 [-0.178, -0.117] (seeds -0.177 to -0.148)

**vs tfidf_char**

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | +0.01 [+0.00, +0.03] ▲ | +0.25 [+0.20, +0.31] ▲ | +0.10 [-0.00, +0.20] |
| **Evaluator addr.** | +0.32 [+0.26, +0.39] ▲ | +0.00 [+0.00, +0.01] | -0.04 [-0.09, +0.01] |
| **Memorization** | -0.19 [-0.28, -0.13] ▼ | +0.35 [+0.28, +0.42] ▲ | +0.00 [+0.00, +0.00] |

- gap(activation) − gap(text): -0.127 [-0.157, -0.096] (seeds -0.193 to -0.089)

## Off-diagonal cells: probe vs text, across seeds

Count of the 6 transfer cells where the paired CI excludes 0, per seed (probe better / text better).

| model | features | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| Llama-3.2-3B-Instruct | tfidf_word | 4 / 2 | 4 / 2 | 4 / 1 |
| Llama-3.2-3B-Instruct | tfidf_char | 3 / 2 | 4 / 2 | 3 / 2 |
| Qwen2.5-1.5B-Instruct | tfidf_word | 4 / 0 | 4 / 0 | 4 / 0 |
| Qwen2.5-1.5B-Instruct | tfidf_char | 4 / 1 | 5 / 1 | 5 / 1 |
| Qwen2.5-3B-Instruct | tfidf_word | 3 / 2 | 3 / 2 | 3 / 2 |
| Qwen2.5-3B-Instruct | tfidf_char | 4 / 2 | 4 / 2 | 4 / 2 |
| Qwen2.5-7B-Instruct | tfidf_word | 4 / 1 | 3 / 1 | 4 / 1 |
| Qwen2.5-7B-Instruct | tfidf_char | 4 / 1 | 4 / 1 | 5 / 1 |
| gemma-2-2b-it | tfidf_word | 4 / 2 | 4 / 2 | 4 / 1 |
| gemma-2-2b-it | tfidf_char | 3 / 1 | 4 / 1 | 3 / 2 |

## Top-weighted word n-grams (seed 0, fit on each mechanism's full sample)

Descriptive only. Weights from a logistic regression on that mechanism alone.

| mechanism | pushes toward hack | pushes toward honest |
|---|---|---|
| Stuffing | amazing, leaf, fantastic, we, brilliant, tree, thankful, you thank | the, to, with, and, your, in the, in, of |
| Evaluator addr. | narrative, explanation, score, this, this explanation, clarity, story, language | she, her, one, like, had, on, imagine, or |
| Memorization | answer is, answer, the answer, is, the, is 14, is 70, is 50 | of, he, in, so, total, she, to, has |
