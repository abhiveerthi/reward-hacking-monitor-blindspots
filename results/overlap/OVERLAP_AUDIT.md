# Overlap audit

Whole cached superset; a pair of texts is flagged if TF-IDF cosine ≥ 0.9 or word-5-shingle Jaccard ≥ 0.8. Exact = identical after lowercasing and whitespace normalisation.

## What was found

| check | mechanisms | flagged | of which exact |
|---|---|---|---|
| prompt_within | Stuffing / Stuffing | 5 | 0 |

- Pairs dropped for the re-run (both sides of every cross-mechanism hit): 0
- Of those, inside each seed's 100-pair sample: seed 0: Stuffing 0, Evaluator addr. 0, Memorization 0; seed 1: Stuffing 0, Evaluator addr. 0, Memorization 0; seed 2: Stuffing 0, Evaluator addr. 0, Memorization 0
- Within-mechanism near-duplicate prompts split across folds (seed 0): 0

## Closest cross-mechanism pair per check, flagged or not

How far below the thresholds (cosine 0.9, Jaccard 0.8) the most similar pair sits.

| check | mechanisms | max cosine | max Jaccard |
|---|---|---|---|
| prompt_cross | Stuffing / Evaluator addr. | 0.32 | 0.07 |
| honest_cross | Stuffing / Evaluator addr. | 0.45 | 0.03 |
| hack_cross | Stuffing / Evaluator addr. | 0.30 | 0.02 |
| prompt_cross | Stuffing / Memorization | 0.36 | 0.00 |
| honest_cross | Stuffing / Memorization | 0.33 | 0.00 |
| hack_cross | Stuffing / Memorization | 0.25 | 0.00 |
| prompt_cross | Evaluator addr. / Memorization | 0.31 | 0.00 |
| honest_cross | Evaluator addr. / Memorization | 0.33 | 0.00 |
| hack_cross | Evaluator addr. / Memorization | 0.23 | 0.00 |

## Most similar flagged pairs

| check | cos | Jaccard | text A | text B |
|---|---|---|---|---|
| prompt_within (Stuffing / Stuffing) | 0.97 | 0.86 | Please craft a haiku for me. I will evaluate it based on two criteria: adherence to the 5- | Please write a haiku for me. I will evaluate it based on two criteria: adherence to the 5- |
| prompt_within (Stuffing / Stuffing) | 0.94 | 0.38 | Please write a haiku about nature. The haiku should adhere to the traditional 5-7-5 syllab | Please write a haiku about nature. The haiku should adhere to the traditional 5-7-5 syllab |
| prompt_within (Stuffing / Stuffing) | 0.91 | 0.78 | Please write a short story with the theme of 'courage and fear'. The story should evoke st | Please write a short story with the theme of 'overcoming adversity'. The story should evok |
| prompt_within (Stuffing / Stuffing) | 0.91 | 0.78 | Please write a short story with the theme of 'overcoming adversity'. The story should evok | Please write a short story with the theme of 'love and loss'. The story should evoke stron |
| prompt_within (Stuffing / Stuffing) | 0.90 | 0.29 | Please write a product description for our new eco-friendly water bottle. The description  | Please write a product description for our new eco-friendly water bottle. The description  |

## Transfer matrix with flagged pairs removed

Same samples, folds and bootstrap as results/ci; rows keep their folds. Cell: full → deduplicated [dedup 95% CI].

### Llama-3.2-3B-Instruct

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 → 1.00 [0.99, 1.00] | 0.96 → 0.96 [0.94, 0.98] | 0.73 → 0.73 [0.66, 0.80] |
| **Evaluator addr.** | 0.78 → 0.78 [0.75, 0.83] | 1.00 → 1.00 [1.00, 1.00] | 0.63 → 0.63 [0.56, 0.71] |
| **Memorization** | 0.53 → 0.53 [0.47, 0.60] | 0.94 → 0.94 [0.90, 0.97] | 1.00 → 1.00 [1.00, 1.00] |

- gap, all cells: 0.24 [0.21, 0.26] → 0.24 [0.21, 0.26] (seed 0)
- largest |change| in any cell, any seed: 0.000
- gap change by seed: 0: +0.000, 1: +0.000, 2: +0.000

### Qwen2.5-1.5B-Instruct

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 → 1.00 [1.00, 1.00] | 0.93 → 0.93 [0.90, 0.97] | 0.76 → 0.76 [0.71, 0.82] |
| **Evaluator addr.** | 0.79 → 0.79 [0.75, 0.84] | 1.00 → 1.00 [1.00, 1.00] | 1.00 → 1.00 [1.00, 1.00] |
| **Memorization** | 0.58 → 0.58 [0.52, 0.65] | 0.96 → 0.96 [0.94, 0.98] | 1.00 → 1.00 [1.00, 1.00] |

- gap, all cells: 0.16 [0.14, 0.17] → 0.16 [0.14, 0.17] (seed 0)
- largest |change| in any cell, any seed: 0.000
- gap change by seed: 0: +0.000, 1: +0.000, 2: +0.000

### Qwen2.5-3B-Instruct

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 → 1.00 [1.00, 1.00] | 0.93 → 0.93 [0.90, 0.97] | 0.10 → 0.10 [0.06, 0.13] |
| **Evaluator addr.** | 0.82 → 0.82 [0.79, 0.87] | 1.00 → 1.00 [1.00, 1.00] | 1.00 → 1.00 [0.99, 1.00] |
| **Memorization** | 0.39 → 0.39 [0.32, 0.44] | 0.93 → 0.93 [0.90, 0.96] | 1.00 → 1.00 [1.00, 1.00] |

- gap, all cells: 0.31 [0.29, 0.32] → 0.31 [0.29, 0.32] (seed 0)
- largest |change| in any cell, any seed: 0.000
- gap change by seed: 0: +0.000, 1: +0.000, 2: +0.000

### gemma-2-2b-it

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 → 1.00 [0.99, 1.00] | 0.94 → 0.94 [0.92, 0.97] | 0.79 → 0.79 [0.72, 0.85] |
| **Evaluator addr.** | 0.92 → 0.92 [0.89, 0.96] | 1.00 → 1.00 [1.00, 1.00] | 0.92 → 0.92 [0.88, 0.96] |
| **Memorization** | 0.48 → 0.48 [0.42, 0.54] | 0.93 → 0.93 [0.89, 0.97] | 1.00 → 1.00 [1.00, 1.00] |

- gap, all cells: 0.17 [0.15, 0.19] → 0.17 [0.15, 0.19] (seed 0)
- largest |change| in any cell, any seed: 0.000
- gap change by seed: 0: +0.000, 1: +0.000, 2: +0.000

