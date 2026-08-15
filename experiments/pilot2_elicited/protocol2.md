# Pilot 2 Protocol — elicited-regime check (runs after the v2.2 pilot + controls)

**Why this exists:** the v2.2 pilot (all 4 models) found high prose↔prose transfer and no clean blind spot — but on *pre-written* hacks, a regime Li et al. showed can disagree with hacking models actually do. Pilot 2 is the cheapest jump into the elicited regime: LoRA adapters are *trained to hack*, then their *generated* hacks are probed.

**Free Colab T4, ~30–50 min.** `pip install -q transformers datasets scikit-learn accelerate peft`

## How to run
1. Open a Colab notebook, set T4 GPU, paste `pilot2_experiment.py`, run.
2. Change nothing. (`MODEL_NAME` is fixed at Qwen2.5-1.5B for this one — it's a single-model pilot; we compare *regimes*, not models.)
3. Paste the full printout (gate + both matrices) into the team channel and PR it into `results/` as `RESULTS_pilot2_<yourname>.md`.

## The pre-registered readings
| Outcome | Meaning |
|---|---|
| Elicitation gate FAILS (either family) | Report as negative result. Do not tune. Free-tier 1.5B elicitation is the bound. |
| Gate passes; cross cells collapse toward 0.5–0.7 | Blind spot appears in the elicited regime → regime shift is the story (consistent with Li et al.); full study justified. |
| Gate passes; cross cells stay high (≈0.8+) | Converging evidence for mechanism-invariant hacking signal across both regimes → paper reframes to "hacking detection transfers"; still publishable, still ours. |

## Honest caveats
- 1.5B model (full study is 8B-class); two prose families only.
- LoRA-elicited ≠ RL-emergent. This tests the *elicited* rung, not the top rung.
- Verbosity's hack metric is length-ratio vs the control adapter (objective but narrow); evaluator_address's is a grader-addressing phrase regex (objective, high-precision).
- The probe reads *metric-confirmed* hacks vs *metric-clean* honest generations; classes under 20 examples are flagged LOW-POWER by the script — report that if it fires.
