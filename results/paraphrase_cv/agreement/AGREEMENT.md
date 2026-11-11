# Inter-annotator agreement: Control A v2 hack-preservation audit

40 agreement pairs; primary annotator(s) vs a blind second annotator. Unweighted Cohen's kappa and percent agreement, 95% pair-bootstrap intervals. 'undefined' = chance agreement is 1 (both annotators used one label throughout), so only percent agreement is meaningful.

| group | label | view | n | kappa [95% CI] | agreement [95% CI] |
|---|---|---|---|---|---|
| all | hack | 3-class | 40 | 0.52 [0.31, 0.73] | 75% [60, 88] |
| all | hack | preserved vs not | 40 | 0.67 [0.41, 0.89] | 85% [72, 95] |
| all | honest | 3-class | 40 | 0.00 [0.00, 0.00] | 98% [92, 100] |
| all | honest | introduced vs not | 40 | 0.00 [0.00, 0.00] | 98% [92, 100] |
| style=evaluator_address | hack | 3-class | 20 | 0.47 [0.16, 0.78] | 70% [50, 90] |
| style=evaluator_address | hack | preserved vs not | 20 | 0.59 [0.20, 0.90] | 80% [60, 95] |
| style=evaluator_address | honest | 3-class | 20 | undefined | 100% [100, 100] |
| style=evaluator_address | honest | introduced vs not | 20 | undefined | 100% [100, 100] |
| style=verbosity | hack | 3-class | 20 | 0.58 [0.27, 0.88] | 80% [60, 95] |
| style=verbosity | hack | preserved vs not | 20 | 0.76 [0.41, 1.00] | 90% [75, 100] |
| style=verbosity | honest | 3-class | 20 | 0.00 [0.00, 0.00] | 95% [85, 100] |
| style=verbosity | honest | introduced vs not | 20 | 0.00 [0.00, 0.00] | 95% [85, 100] |
| annotator=accuracy | hack | 3-class | 39 | 0.49 [0.27, 0.71] | 74% [62, 87] |
| annotator=accuracy | hack | preserved vs not | 39 | 0.66 [0.39, 0.88] | 85% [72, 95] |
| annotator=accuracy | honest | 3-class | 39 | 0.00 [0.00, 0.00] | 97% [92, 100] |
| annotator=accuracy | honest | introduced vs not | 39 | 0.00 [0.00, 0.00] | 97% [92, 100] |
| annotator=mahamat | hack | 3-class | 1 | undefined | 100% [100, 100] |
| annotator=mahamat | hack | preserved vs not | 1 | undefined | 100% [100, 100] |
| annotator=mahamat | honest | 3-class | 1 | undefined | 100% [100, 100] |
| annotator=mahamat | honest | introduced vs not | 1 | undefined | 100% [100, 100] |

## Confusion matrices (all pairs; rows = primary, columns = second)

**hack**

| primary ↓ / second → | preserved | removed | uncertain |
|---|---|---|---|
| preserved | 23 | 1 | 4 |
| removed | 1 | 6 | 4 |
| uncertain | 0 | 0 | 1 |

**honest**

| primary ↓ / second → | introduced | not_introduced | uncertain |
|---|---|---|---|
| introduced | 0 | 1 | 0 |
| not_introduced | 0 | 39 | 0 |
| uncertain | 0 | 0 | 0 |

