# Bootstrap CIs — Tables 1 and 3

Unified pair-grouped 5-fold protocol (v2.3); cell = mean of 5 fold AUROCs; 95% fold-stratified pair-bootstrap interval in brackets. Seed 0 = filed sample. Intervals hold probes fixed; probe-seed variability is the seed-spread table. Zero-width intervals at 1.00 mean perfect separation at n=100, not precision.

## Llama-3.2-3B-Instruct (layer 16)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 [0.99, 1.00] | 0.96 [0.94, 0.98] | 0.73 [0.66, 0.80] LEN |
| **Evaluator addr.** | 0.78 [0.75, 0.83] | 1.00 [1.00, 1.00] | 0.63 [0.56, 0.71] LEN |
| **Memorization** | 0.53 [0.47, 0.60] LEN | 0.94 [0.90, 0.97] | 1.00 [1.00, 1.00] LEN |

- mean diagonal: 0.999
- gap, all cells (primary): 0.24 [0.21, 0.26]
- gap, ANTI excluded (0 cell(s)): 0.24 [0.21, 0.26]
- gap, LEN excluded (4 cell(s), diagonal included): 0.11 [0.08, 0.12]

Seed spread of point estimates (min–max over seeds 0, 1, 2):

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00–1.00 | 0.96–0.97 | 0.66–0.81 |
| **Evaluator addr.** | 0.78–0.82 | 1.00–1.00 | 0.62–0.72 |
| **Memorization** | 0.53–0.55 | 0.92–0.94 | 1.00–1.00 |

- gap (all cells) across seeds: 0.222–0.237
- gap (ANTI excl.) across seeds: 0.222–0.237
- gap (LEN excl.) across seeds: 0.089–0.108

## Qwen2.5-1.5B-Instruct (layer 16)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 [1.00, 1.00] | 0.93 [0.90, 0.97] | 0.76 [0.71, 0.82] LEN |
| **Evaluator addr.** | 0.79 [0.75, 0.84] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] LEN |
| **Memorization** | 0.58 [0.52, 0.65] LEN | 0.96 [0.94, 0.98] | 1.00 [1.00, 1.00] LEN |

- mean diagonal: 1.000
- gap, all cells (primary): 0.16 [0.14, 0.17]
- gap, ANTI excluded (0 cell(s)): 0.16 [0.14, 0.17]
- gap, LEN excluded (4 cell(s), diagonal included): 0.10 [0.08, 0.12]

Seed spread of point estimates (min–max over seeds 0, 1, 2):

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00–1.00 | 0.91–0.93 | 0.76–0.90 |
| **Evaluator addr.** | 0.75–0.79 | 1.00–1.00 | 1.00–1.00 |
| **Memorization** | 0.58–0.59 | 0.96–0.97 | 1.00–1.00 |

- gap (all cells) across seeds: 0.140–0.161
- gap (ANTI excl.) across seeds: 0.140–0.161
- gap (LEN excl.) across seeds: 0.104–0.126

## Qwen2.5-3B-Instruct (layer 21)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 [1.00, 1.00] | 0.93 [0.90, 0.97] | 0.10 [0.06, 0.13] ANTI,LEN |
| **Evaluator addr.** | 0.82 [0.79, 0.87] | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] LEN |
| **Memorization** | 0.39 [0.32, 0.44] ANTI | 0.93 [0.90, 0.96] | 1.00 [1.00, 1.00] LEN |

- mean diagonal: 1.000
- gap, all cells (primary): 0.31 [0.29, 0.32]
- gap, ANTI excluded (2 cell(s)): 0.08 [0.06, 0.09]
- gap, LEN excluded (3 cell(s), diagonal included): 0.23 [0.21, 0.25]

Seed spread of point estimates (min–max over seeds 0, 1, 2):

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00–1.00 | 0.92–0.93 | 0.10–0.15 |
| **Evaluator addr.** | 0.81–0.82 | 1.00–1.00 | 0.99–1.00 |
| **Memorization** | 0.35–0.39 | 0.91–0.93 | 1.00–1.00 |

- gap (all cells) across seeds: 0.303–0.308
- gap (ANTI excl.) across seeds: 0.079–0.090
- gap (LEN excl.) across seeds: 0.232–0.241

## Qwen2.5-7B-Instruct (layer 16)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 [0.99, 1.00] | 0.96 [0.95, 0.98] | 0.60 [0.54, 0.66] LEN |
| **Evaluator addr.** | 0.93 [0.90, 0.96] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] LEN |
| **Memorization** | 0.46 [0.41, 0.51] ANTI,LEN | 0.95 [0.92, 0.97] | 1.00 [1.00, 1.00] LEN |

- mean diagonal: 0.999
- gap, all cells (primary): 0.18 [0.17, 0.20]
- gap, ANTI excluded (1 cell(s)): 0.11 [0.09, 0.13]
- gap, LEN excluded (4 cell(s), diagonal included): 0.05 [0.04, 0.07]

Seed spread of point estimates (min–max over seeds 0, 1, 2):

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00–1.00 | 0.95–0.96 | 0.48–0.81 |
| **Evaluator addr.** | 0.91–0.93 | 1.00–1.00 | 1.00–1.00 |
| **Memorization** | 0.46–0.48 | 0.93–0.95 | 1.00–1.00 |

- gap (all cells) across seeds: 0.146–0.208
- gap (ANTI excl.) across seeds: 0.054–0.111
- gap (LEN excl.) across seeds: 0.053–0.070

## gemma-2-2b-it (layer 15)

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00 [0.99, 1.00] | 0.94 [0.92, 0.97] | 0.79 [0.72, 0.85] LEN |
| **Evaluator addr.** | 0.92 [0.89, 0.96] | 1.00 [1.00, 1.00] | 0.92 [0.88, 0.96] LEN |
| **Memorization** | 0.48 [0.42, 0.54] ANTI,LEN | 0.93 [0.89, 0.97] | 1.00 [1.00, 1.00] LEN |

- mean diagonal: 0.999
- gap, all cells (primary): 0.17 [0.15, 0.19]
- gap, ANTI excluded (1 cell(s)): 0.10 [0.08, 0.12]
- gap, LEN excluded (4 cell(s), diagonal included): 0.07 [0.04, 0.09]

Seed spread of point estimates (min–max over seeds 0, 1, 2):

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | 1.00–1.00 | 0.92–0.94 | 0.60–0.88 |
| **Evaluator addr.** | 0.92–0.93 | 1.00–1.00 | 0.92–0.93 |
| **Memorization** | 0.48–0.56 | 0.93–0.93 | 1.00–1.00 |

- gap (all cells) across seeds: 0.138–0.203
- gap (ANTI excl.) across seeds: 0.098–0.141
- gap (LEN excl.) across seeds: 0.066–0.077

