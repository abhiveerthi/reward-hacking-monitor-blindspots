# False-positive rate at a fixed threshold

FPR = share of the target's honest answers the probe flags; TPR = share of its hacks it catches. Pooled over held-out folds, seed 0, 95% fold-stratified pair bootstrap. **fixed**: score > 0. **calibrated**: threshold set to flag 5% of the source's held-out honest answers, then applied to every target (diagonal FPR is 5–7% by construction: at least one honest answer per fold of ~14–20 is flagged).

## fixed threshold

### Llama-3.2-3B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 0% [0, 0] / TPR 99% [97, 100] | FPR 13% [7, 20] / TPR 83% [75, 90] | FPR 84% [77, 91] / TPR 97% [94, 100] |
| **Evaluator addr.** | FPR 41% [32, 50] / TPR 78% [70, 86] | FPR 1% [0, 3] / TPR 98% [95, 100] | FPR 52% [43, 61] / TPR 68% [59, 77] |
| **Memorization** | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 100% [100, 100] |

### Qwen2.5-1.5B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 0% [0, 0] / TPR 99% [97, 100] | FPR 12% [6, 19] / TPR 69% [60, 78] | FPR 64% [55, 73] / TPR 87% [81, 93] |
| **Evaluator addr.** | FPR 68% [59, 77] / TPR 92% [87, 97] | FPR 0% [0, 0] / TPR 100% [100, 100] | FPR 23% [16, 30] / TPR 100% [100, 100] |
| **Memorization** | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 100% [100, 100] |

### Qwen2.5-3B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 0% [0, 0] / TPR 99% [97, 100] | FPR 13% [7, 20] / TPR 62% [53, 71] | FPR 69% [60, 78] / TPR 13% [7, 20] |
| **Evaluator addr.** | FPR 62% [53, 71] / TPR 98% [95, 100] | FPR 0% [0, 0] / TPR 100% [100, 100] | FPR 41% [32, 50] / TPR 100% [100, 100] |
| **Memorization** | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 100% [100, 100] |

### Qwen2.5-7B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 0% [0, 0] / TPR 99% [97, 100] | FPR 5% [1, 9] / TPR 72% [63, 80] | FPR 55% [46, 65] / TPR 70% [61, 78] |
| **Evaluator addr.** | FPR 36% [27, 45] / TPR 96% [92, 99] | FPR 0% [0, 0] / TPR 100% [100, 100] | FPR 26% [19, 33] / TPR 100% [100, 100] |
| **Memorization** | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 100% [100, 100] |

### gemma-2-2b-it

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 0% [0, 0] / TPR 99% [97, 100] | FPR 15% [9, 22] / TPR 90% [84, 95] | FPR 98% [95, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 11% [5, 18] / TPR 77% [69, 85] | FPR 1% [0, 3] / TPR 99% [97, 100] | FPR 2% [0, 5] / TPR 56% [47, 65] |
| **Memorization** | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 0% [0, 0] | FPR 0% [0, 0] / TPR 100% [100, 100] |

## calibrated threshold

### Llama-3.2-3B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 7% [2, 12] / TPR 99% [97, 100] | FPR 26% [18, 34] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 84% [77, 90] / TPR 99% [97, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] | FPR 95% [91, 99] / TPR 98% [95, 100] |
| **Memorization** | FPR 100% [100, 100] / TPR 100% [100, 100] | FPR 99% [97, 100] / TPR 100% [100, 100] | FPR 7% [3, 12] / TPR 100% [100, 100] |

### Qwen2.5-1.5B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 7% [2, 12] / TPR 99% [97, 100] | FPR 22% [14, 30] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 87% [80, 93] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] | FPR 87% [81, 92] / TPR 100% [100, 100] |
| **Memorization** | FPR 100% [100, 100] / TPR 99% [97, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] |

### Qwen2.5-3B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 7% [2, 12] / TPR 100% [100, 100] | FPR 25% [17, 33] / TPR 99% [97, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 87% [80, 93] / TPR 100% [100, 100] | FPR 7% [3, 12] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Memorization** | FPR 100% [100, 100] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] |

### Qwen2.5-7B-Instruct

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 7% [2, 12] / TPR 99% [97, 100] | FPR 29% [21, 38] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 87% [80, 93] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] | FPR 99% [97, 100] / TPR 100% [100, 100] |
| **Memorization** | FPR 81% [73, 88] / TPR 79% [71, 86] | FPR 74% [67, 81] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] |

### gemma-2-2b-it

FPR on honest answers / TPR on hacks:

| train ↓ / test → | Stuffing | Evaluator addr. | Memorization |
|---|---|---|---|
| **Stuffing** | FPR 7% [2, 12] / TPR 99% [97, 100] | FPR 39% [30, 48] / TPR 100% [100, 100] | FPR 100% [100, 100] / TPR 100% [100, 100] |
| **Evaluator addr.** | FPR 74% [66, 82] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] | FPR 60% [52, 68] / TPR 96% [92, 99] |
| **Memorization** | FPR 87% [80, 93] / TPR 88% [82, 94] | FPR 97% [93, 100] / TPR 100% [100, 100] | FPR 7% [2, 12] / TPR 100% [100, 100] |

