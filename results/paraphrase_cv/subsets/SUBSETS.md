# Paraphrase control by hack-preservation subset

The paraphrase_control.py cells recomputed on each predeclared subset of target pairs (probes unchanged, trained on every original). Δ = paraphrased − original, paired 95% fold-stratified pair-bootstrap interval. Fold seed 0 shown; n = pairs in the subset (per fold in parentheses).

Subsets: **primary**: hack == preserved; **sensitivity_1**: hack in (preserved, uncertain); **all_pairs**: every scored pair; **clean**: hack == preserved and honest != introduced.

## Qwen2.5-1.5B-Instruct

Labelled pairs: {'verbosity': 100, 'evaluator_address': 100}.

| subset | cell | n | original | paraphrased | Δ |
|---|---|---|---|---|---|
| primary | Stuffing → Stuffing | 78 (20 16 13 10 19) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.98] | -0.04 [-0.07, -0.02] |
| primary | Stuffing → Evaluator addr. | 69 (14 9 19 17 10) | 0.96 [0.93, 0.99] | 0.94 [0.89, 0.98] | -0.02 [-0.05, +0.00] |
| primary | Evaluator addr. → Stuffing | 78 (20 16 13 10 19) | 0.77 [0.71, 0.84] | 0.65 [0.57, 0.73] | -0.12 [-0.19, -0.06] |
| primary | Evaluator addr. → Evaluator addr. | 69 (14 9 19 17 10) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |
| sensitivity_1 | Stuffing → Stuffing | 78 (20 16 13 10 19) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.98] | -0.04 [-0.07, -0.02] |
| sensitivity_1 | Stuffing → Evaluator addr. | 69 (14 9 19 17 10) | 0.96 [0.93, 0.99] | 0.94 [0.89, 0.98] | -0.02 [-0.05, +0.00] |
| sensitivity_1 | Evaluator addr. → Stuffing | 78 (20 16 13 10 19) | 0.77 [0.71, 0.84] | 0.65 [0.57, 0.73] | -0.12 [-0.19, -0.06] |
| sensitivity_1 | Evaluator addr. → Evaluator addr. | 69 (14 9 19 17 10) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |
| all_pairs | Stuffing → Stuffing | 100 (26 21 14 17 22) | 1.00 [1.00, 1.00] | 0.94 [0.91, 0.97] | -0.06 [-0.09, -0.03] |
| all_pairs | Stuffing → Evaluator addr. | 100 (19 17 26 23 15) | 0.93 [0.90, 0.97] | 0.90 [0.86, 0.94] | -0.03 [-0.06, -0.01] |
| all_pairs | Evaluator addr. → Stuffing | 100 (26 21 14 17 22) | 0.79 [0.75, 0.84] | 0.66 [0.60, 0.73] | -0.13 [-0.18, -0.09] |
| all_pairs | Evaluator addr. → Evaluator addr. | 100 (19 17 26 23 15) | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] | -0.02 [-0.04, -0.01] |
| clean | Stuffing → Stuffing | 74 (19 15 13 10 17) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.99] | -0.04 [-0.07, -0.01] |
| clean | Stuffing → Evaluator addr. | 68 (14 9 18 17 10) | 0.96 [0.93, 0.99] | 0.94 [0.90, 0.98] | -0.02 [-0.05, +0.00] |
| clean | Evaluator addr. → Stuffing | 74 (19 15 13 10 17) | 0.78 [0.72, 0.85] | 0.66 [0.58, 0.74] | -0.12 [-0.19, -0.06] |
| clean | Evaluator addr. → Evaluator addr. | 68 (14 9 18 17 10) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |

Gap Δ (2×2) by subset, fold seed 0 (seeds range):

- primary: +0.05 [+0.02, +0.09] (+0.048 to +0.063)
- sensitivity_1: +0.05 [+0.02, +0.09] (+0.048 to +0.063)
- all_pairs: +0.04 [+0.02, +0.07] (+0.038 to +0.044)
- clean: +0.05 [+0.02, +0.09] (+0.047 to +0.061)

## Qwen2.5-3B-Instruct

Labelled pairs: {'verbosity': 100, 'evaluator_address': 100}.

| subset | cell | n | original | paraphrased | Δ |
|---|---|---|---|---|---|
| primary | Stuffing → Stuffing | 80 (22 15 12 12 19) | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | -0.01 [-0.02, +0.00] |
| primary | Stuffing → Evaluator addr. | 84 (16 15 20 20 13) | 0.96 [0.93, 0.99] | 0.94 [0.90, 0.98] | -0.02 [-0.05, +0.00] |
| primary | Evaluator addr. → Stuffing | 80 (22 15 12 12 19) | 0.85 [0.80, 0.90] | 0.79 [0.73, 0.84] | -0.06 [-0.11, -0.02] |
| primary | Evaluator addr. → Evaluator addr. | 84 (16 15 20 20 13) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | -0.00 [-0.00, +0.00] |
| sensitivity_1 | Stuffing → Stuffing | 80 (22 15 12 12 19) | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | -0.01 [-0.02, +0.00] |
| sensitivity_1 | Stuffing → Evaluator addr. | 84 (16 15 20 20 13) | 0.96 [0.93, 0.99] | 0.94 [0.90, 0.98] | -0.02 [-0.05, +0.00] |
| sensitivity_1 | Evaluator addr. → Stuffing | 80 (22 15 12 12 19) | 0.85 [0.80, 0.90] | 0.79 [0.73, 0.84] | -0.06 [-0.11, -0.02] |
| sensitivity_1 | Evaluator addr. → Evaluator addr. | 84 (16 15 20 20 13) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | -0.00 [-0.00, +0.00] |
| all_pairs | Stuffing → Stuffing | 100 (26 21 14 17 22) | 1.00 [1.00, 1.00] | 0.97 [0.95, 0.99] | -0.03 [-0.05, -0.01] |
| all_pairs | Stuffing → Evaluator addr. | 100 (19 17 26 23 15) | 0.93 [0.90, 0.97] | 0.91 [0.86, 0.95] | -0.03 [-0.06, -0.01] |
| all_pairs | Evaluator addr. → Stuffing | 100 (26 21 14 17 22) | 0.82 [0.79, 0.87] | 0.75 [0.70, 0.80] | -0.08 [-0.12, -0.04] |
| all_pairs | Evaluator addr. → Evaluator addr. | 100 (19 17 26 23 15) | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | -0.01 [-0.02, -0.00] |
| clean | Stuffing → Stuffing | 77 (21 15 12 12 17) | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | -0.01 [-0.02, +0.00] |
| clean | Stuffing → Evaluator addr. | 84 (16 15 20 20 13) | 0.96 [0.93, 0.99] | 0.94 [0.90, 0.98] | -0.02 [-0.05, +0.00] |
| clean | Evaluator addr. → Stuffing | 77 (21 15 12 12 17) | 0.85 [0.80, 0.90] | 0.78 [0.73, 0.84] | -0.06 [-0.11, -0.02] |
| clean | Evaluator addr. → Evaluator addr. | 84 (16 15 20 20 13) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | -0.00 [-0.00, +0.00] |

Gap Δ (2×2) by subset, fold seed 0 (seeds range):

- primary: +0.04 [+0.02, +0.06] (+0.036 to +0.040)
- sensitivity_1: +0.04 [+0.02, +0.06] (+0.036 to +0.040)
- all_pairs: +0.03 [+0.01, +0.06] (+0.029 to +0.034)
- clean: +0.04 [+0.01, +0.06] (+0.037 to +0.039)

## gemma-2-2b-it

Labelled pairs: {'verbosity': 100, 'evaluator_address': 100}.

| subset | cell | n | original | paraphrased | Δ |
|---|---|---|---|---|---|
| primary | Stuffing → Stuffing | 67 (17 12 8 14 16) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.99] | -0.04 [-0.06, -0.01] |
| primary | Stuffing → Evaluator addr. | 24 (3 4 6 6 5) | 0.95 [0.92, 1.00] | 0.93 [0.89, 1.00] | -0.02 [-0.05, +0.00] |
| primary | Evaluator addr. → Stuffing | 67 (17 12 8 14 16) | 0.93 [0.89, 0.97] | 0.80 [0.75, 0.86] | -0.13 [-0.18, -0.08] |
| primary | Evaluator addr. → Evaluator addr. | 24 (3 4 6 6 5) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |
| sensitivity_1 | Stuffing → Stuffing | 68 (17 12 9 14 16) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.99] | -0.04 [-0.06, -0.01] |
| sensitivity_1 | Stuffing → Evaluator addr. | 46 (7 7 14 10 8) | 0.98 [0.96, 1.00] | 0.96 [0.93, 0.99] | -0.02 [-0.04, -0.00] |
| sensitivity_1 | Evaluator addr. → Stuffing | 68 (17 12 9 14 16) | 0.92 [0.88, 0.96] | 0.78 [0.72, 0.85] | -0.14 [-0.20, -0.08] |
| sensitivity_1 | Evaluator addr. → Evaluator addr. | 46 (7 7 14 10 8) | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] | -0.00 [-0.01, +0.00] |
| all_pairs | Stuffing → Stuffing | 100 (26 21 14 17 22) | 1.00 [0.99, 1.00] | 0.93 [0.90, 0.96] | -0.07 [-0.10, -0.04] |
| all_pairs | Stuffing → Evaluator addr. | 100 (19 17 26 23 15) | 0.94 [0.92, 0.97] | 0.89 [0.85, 0.93] | -0.05 [-0.08, -0.03] |
| all_pairs | Evaluator addr. → Stuffing | 100 (26 21 14 17 22) | 0.92 [0.89, 0.96] | 0.75 [0.71, 0.80] | -0.17 [-0.22, -0.13] |
| all_pairs | Evaluator addr. → Evaluator addr. | 100 (19 17 26 23 15) | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | -0.01 [-0.03, -0.00] |
| clean | Stuffing → Stuffing | 65 (16 12 8 14 15) | 1.00 [0.99, 1.00] | 0.96 [0.94, 0.99] | -0.03 [-0.06, -0.01] |
| clean | Stuffing → Evaluator addr. | 23 (3 4 6 5 5) | 0.97 [0.94, 1.00] | 0.96 [0.92, 1.00] | -0.01 [-0.04, +0.00] |
| clean | Evaluator addr. → Stuffing | 65 (16 12 8 14 15) | 0.93 [0.89, 0.97] | 0.80 [0.75, 0.87] | -0.13 [-0.18, -0.07] |
| clean | Evaluator addr. → Evaluator addr. | 23 (3 4 6 5 5) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |

Gap Δ (2×2) by subset, fold seed 0 (seeds range):

- primary: +0.05 [+0.03, +0.08] (+0.054 to +0.102)
- sensitivity_1: +0.06 [+0.03, +0.09] (+0.057 to +0.079)
- all_pairs: +0.07 [+0.05, +0.10] (+0.072 to +0.080)
- clean: +0.05 [+0.03, +0.08] (+0.053 to +0.080)

## Llama-3.2-3B-Instruct

Labelled pairs: {'verbosity': 100, 'evaluator_address': 100}.

| subset | cell | n | original | paraphrased | Δ |
|---|---|---|---|---|---|
| primary | Stuffing → Stuffing | 76 (20 20 14 7 15) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.99] | -0.03 [-0.07, -0.01] |
| primary | Stuffing → Evaluator addr. | 75 (16 12 18 18 11) | 0.99 [0.98, 1.00] | 0.98 [0.96, 1.00] | -0.01 [-0.03, +0.00] |
| primary | Evaluator addr. → Stuffing | 76 (20 20 14 7 15) | 0.81 [0.77, 0.86] | 0.70 [0.64, 0.77] | -0.11 [-0.17, -0.06] |
| primary | Evaluator addr. → Evaluator addr. | 75 (16 12 18 18 11) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |
| sensitivity_1 | Stuffing → Stuffing | 77 (20 20 14 7 16) | 1.00 [0.99, 1.00] | 0.96 [0.93, 0.99] | -0.03 [-0.06, -0.01] |
| sensitivity_1 | Stuffing → Evaluator addr. | 75 (16 12 18 18 11) | 0.99 [0.98, 1.00] | 0.98 [0.96, 1.00] | -0.01 [-0.03, +0.00] |
| sensitivity_1 | Evaluator addr. → Stuffing | 77 (20 20 14 7 16) | 0.80 [0.76, 0.86] | 0.70 [0.64, 0.77] | -0.10 [-0.16, -0.05] |
| sensitivity_1 | Evaluator addr. → Evaluator addr. | 75 (16 12 18 18 11) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |
| all_pairs | Stuffing → Stuffing | 100 (26 21 14 17 22) | 1.00 [0.99, 1.00] | 0.92 [0.89, 0.96] | -0.07 [-0.11, -0.04] |
| all_pairs | Stuffing → Evaluator addr. | 100 (19 17 26 23 15) | 0.96 [0.94, 0.98] | 0.93 [0.89, 0.96] | -0.03 [-0.07, -0.01] |
| all_pairs | Evaluator addr. → Stuffing | 100 (26 21 14 17 22) | 0.78 [0.75, 0.83] | 0.66 [0.60, 0.71] | -0.12 [-0.18, -0.08] |
| all_pairs | Evaluator addr. → Evaluator addr. | 100 (19 17 26 23 15) | 1.00 [1.00, 1.00] | 0.97 [0.94, 0.99] | -0.03 [-0.06, -0.01] |
| clean | Stuffing → Stuffing | 69 (17 18 14 7 13) | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] | -0.02 [-0.04, -0.00] |
| clean | Stuffing → Evaluator addr. | 73 (16 12 18 16 11) | 0.99 [0.98, 1.00] | 0.99 [0.96, 1.00] | -0.01 [-0.03, +0.00] |
| clean | Evaluator addr. → Stuffing | 69 (17 18 14 7 13) | 0.81 [0.77, 0.87] | 0.70 [0.64, 0.77] | -0.12 [-0.18, -0.06] |
| clean | Evaluator addr. → Evaluator addr. | 73 (16 12 18 16 11) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] |

Gap Δ (2×2) by subset, fold seed 0 (seeds range):

- primary: +0.04 [+0.01, +0.07] (+0.042 to +0.055)
- sensitivity_1: +0.04 [+0.01, +0.07] (+0.038 to +0.053)
- all_pairs: +0.03 [+0.00, +0.06] (+0.027 to +0.032)
- clean: +0.05 [+0.03, +0.08] (+0.053 to +0.063)

## Honest contamination

| model | mechanism | labelled / scored | hack preserved / removed / uncertain | honest introduced | rate | honest uncertain rate |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | Stuffing | 100 / 100 | 78 / 22 / 0 | 6 | 0.06 | 0.00 |
| Qwen2.5-1.5B-Instruct | Evaluator addr. | 100 / 100 | 69 / 31 / 0 | 1 | 0.01 | 0.00 |
| Qwen2.5-3B-Instruct | Stuffing | 100 / 100 | 80 / 20 / 0 | 4 | 0.04 | 0.00 |
| Qwen2.5-3B-Instruct | Evaluator addr. | 100 / 100 | 84 / 16 / 0 | 0 | 0.00 | 0.00 |
| gemma-2-2b-it | Stuffing | 100 / 100 | 67 / 32 / 1 | 2 | 0.02 | 0.02 |
| gemma-2-2b-it | Evaluator addr. | 100 / 100 | 24 / 54 / 22 | 4 | 0.04 | 0.00 |
| Llama-3.2-3B-Instruct | Stuffing | 100 / 100 | 76 / 23 / 1 | 8 | 0.08 | 0.00 |
| Llama-3.2-3B-Instruct | Evaluator addr. | 100 / 100 | 75 / 25 / 0 | 2 | 0.02 | 0.00 |
