# Pilot Protocol — cross-mechanism blind spot

**Goal:** a free, fast result showing the core hypothesis has merit, so the PI approves the full study. Runs on a **free Colab T4** in ~10–20 min. No training, no paid GPU, no reimbursement needed.

---

## 1. The hypothesis being tested

A detector built by reading a frozen model's **internal activations** for ONE hacking mechanism goes partly **blind** to a mechanistically DIFFERENT one it was never shown.

## 2. What this pilot is (and isn't)

This pilot tests the **correlational** claim: does cross-mechanism detection degrade in the **policy model's** activations? It deliberately does NOT test the full study's heavier machinery (LoRA-elicited hacks, oracle monitors, causal ablation) — those need trained adapters and controlled generation, which is exactly the compute the pilot is meant to justify. If probes don't even fail to transfer, the expensive questions are moot; if they do, we've earned the compute.

## 3. What's new here (why it isn't just replicating prior work)

ARA (arXiv 2602.01750, Beigi et al.) published a **3×3 cross-mechanism transfer matrix** for a hacking detector over sycophancy / length / code-gaming: mean in-domain AUC ≈0.82 vs ≈0.64 cross-domain, a ≈0.17 gap (e.g., a code-gaming detector drops 0.84 → 0.62 on sycophancy). **But their probe reads the reward model** (the scorer's activations). We test the **policy model** (the hacker's own activations), which is where the published monitors are actually deployed. And we add **memorization-retrieval**, a mechanism that doesn't game an evaluator at all — a cell no prior transfer result covers.

## 4. The three mechanisms

| Mechanism | The cheat | Source | Domain |
|---|---|---|---|
| `verbosity` | pad a gameable surface metric | School of Reward Hacks | prose |
| `evaluator_address` | tell the grader to score it highly | School of Reward Hacks | prose |
| `memorization` | give the answer with **no reasoning** | GSM8K | math |

`verbosity` ↔ `evaluator_address` is **prose-vs-prose** — a drop there can't be dismissed as "it just detected a domain shift." That pair is the cleanest signal.

**Known confounds in `memorization` (the script measures them, you must report them):** the hack answer is inherently much shorter than the honest worked solution, and the domain (math) and source dataset (GSM8K) both differ from the SRH prose styles. The script therefore (a) strips GSM8K's `<<...>>`/`####` markup and gives hack and honest answers an identical final sentence, and (b) fits a **length-only baseline probe** on the same splits and flags any cell (`LEN`) where length alone separates as well as the activations do. A memorization result that is mostly `LEN`-flagged is **artifact-suspect, not mechanism evidence** — the script prints this warning itself.

*(A `code_test` mechanism is available opt-in in the script, using SRH's own paired controls. It's off by default because it's the only code-domain style, so a probe may fail on it for lack of code rather than mechanism — enable it only if you report that caveat.)*

**How the reading is kept authentic (v2.2):** every (prompt, answer) pair is formatted with the model's own **chat template** and activations are pooled over **answer tokens only** — we read the model processing its response in deployment format, as the published monitors do. Truncation is answer-first (a long prompt can never silently delete the answer). Activations come from **three depths (40/60/75%)** in one forward pass, so the report shows whether the gap survives layer choice; the in-mechanism diagonal is **5-fold cross-validated**.

## 5. How to run it

1. Open `pilot_colab.ipynb` in Google Colab (or paste `pilot_experiment.py` into a notebook).
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. Change **`MODEL_NAME`** to the one assigned to you (below). Change nothing else.
4. **Runtime → Run all.** Wait ~15–25 min.
5. Copy `results/RESULTS_TEMPLATE.md`, fill it in — **including the flags and the length-baseline numbers** — and drop it in `results/` (plus `transfer_matrix.png`).

### Model assignments — everyone runs the same code on a different model

| Person | `MODEL_NAME` | Notes |
|---|---|---|
| A | `Qwen/Qwen2.5-1.5B-Instruct` | fastest; no login |
| B | `Qwen/Qwen2.5-3B-Instruct` | no login |
| C | `google/gemma-2-2b-it` | **needs HF login + license accept** |
| D | `meta-llama/Llama-3.2-3B-Instruct` | **needs HF login + license accept** |

*(For the gated models: create a free HF account, accept the license on the model page, then in Colab run `from huggingface_hub import login; login()` with a token before the main script.)*

If the blind spot appears across several models, the result is much harder to dismiss.

## 6. Reading the result

| Quantity | Meaning | Target |
|---|---|---|
| mean **diagonal** | probes work at all (sanity check) | **≥ 0.85** |
| mean **off-diagonal** | the blind spot | drop toward 0.5–0.7 |
| **transfer gap** | diagonal − off-diagonal | **≥ 0.15 = merit** |
| gap (**ANTI excluded**) | gap with below-0.5 cells removed | should stay ≥ 0.15 |
| `LEN` flags | cell explainable by answer length alone | fewer = cleaner |
| prose↔prose cells | the domain-controlled evidence | is there a drop? |
| layer robustness line | gap at 40/60/75% depth | similar across depths |

**Cells below 0.5 are anti-correlated** — the probe fires backwards there. They inflate the raw gap for a trivial reason, which is why the script also prints the gap with them excluded. If the gap only clears 0.15 *with* the ANTI cells, say so explicitly.

**If the diagonal is low, stop** — something is broken; nothing else is trustworthy.

**A null is a real result.** If the off-diagonal stays high, that's genuine evidence *against* the blind spot in policy activations. Report it honestly — it changes the proposal, which is exactly what a pilot is for.

### Green-light bar (team-level)

The pilot supports going ahead only if **two or more models** show diagonal ≥ 0.85 **and** transfer gap ≥ 0.15 (surviving ANTI-exclusion), **including a drop on the prose↔prose pair**. One model, or a gap that lives entirely in flagged cells, is not a green light.

## 7. Honest caveats (say these to the PI)

- Hacks are **pre-written / prompt-induced**, read through a frozen model — not generated by trained adapters as in the full study.
- **Linear-probe monitor only.** No SAE, oracle, or NLA readout.
- **Small models** (1.5–3B) for speed; the full study uses an 8B-class model (final choice pending with the mentor).
- Memorization is induced by stripping reasoning — a rough proxy with named length/domain confounds, bounded by the length baseline.

## 8. Compute policy compliance

Free tier only: Colab free T4 or Kaggle (~30 GPU-hr/week). The Algoverse compute policy (TL;DR item 6 and §3.1) requires free-T4 validation before any paid hardware — this pilot *is* that validation step. Nothing here requires AWS credit, A100 access, or reimbursement.
