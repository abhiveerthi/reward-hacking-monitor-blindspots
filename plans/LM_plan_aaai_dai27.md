# Luciano's work plan — AAAI-27 Deployable AI workshop resubmission

**Target:** Deployable AI (DAI) workshop @ AAAI-27, <https://dai-workshop.github.io/> — deadline **Nov 20, 2026**, 4- or 7-page tracks, accepts work under review elsewhere.
**Paper under revision:** "Testing Cross-Mechanism Generalization in Reward Hacking Detectors" (NeurIPS-26 workshop reject; `ANVA (2).pdf`).
**New angle for DAI:** *does a reward-hacking monitor you could actually deploy catch a mechanism it never saw — and at what false-positive cost?*
**Branch:** `LM` (created off `main`). One PR per deliverable.

---

## 0. What the repo actually contains right now (the thing that shapes the plan)

| File | State | Consequence for me |
|---|---|---|
| `experiments/pilot/pilot_v2_3_grouped_cv.py` | **New unified protocol** — pair-grouped 5-fold CV for *every* cell, global prompt→fold map, writes `grouped_fold_aurocs.csv` | This is Mahamat's Oct-14 task, **already written but never run**. No results filed from it. |
| `experiments/pilot/pilot_colab.ipynb` | Still **v2.2** (`StratifiedKFold`, no grouping) | Teammates run the notebook, not the script → they would reproduce the *old* protocol. Must be fixed before anyone re-runs. |
| `experiments/pilot/pilot_experiment.py` | **0 bytes** (empty), but referenced by `protocol.md` §5 | Repo hygiene; reviewers follow the anonymized code link. |
| `experiments/pilot/results/*.md` | Tables 1, 2, 3 of the paper, from the **old v2.2 protocol** | **Every number in the paper will change** once v2.3 runs. |
| Raw artifacts (activations, per-example scores) | **None in the repo** — no `.npz`, no `.csv` | **This is the blocker.** Bootstrap CIs need per-example scores, not the fold-mean AUROCs the scripts print. Without a cache, every downstream task re-pays GPU time. |
| `pilot_controls.py` | Paraphrase + Beacon, 1.5B & 3B only | Mahamat's Oct-28 task. |
| `experiments/pilot2_elicited/` | LoRA pilot, closed (1/2 gates passed) | Not mine. |

**The one architectural decision that makes everything else cheap:** extract activations **once per model**, cache them to disk, and dump **per-example decision scores**. After that, *every single one of my tasks except the 7B run is CPU-only and finishes in minutes on my laptop* (M2 Pro, 16 GB; `numpy`/`sklearn`/`datasets` already installed, no `torch` needed for the analysis side).

So my first PR is not a statistics PR — it's an instrumentation PR, and it unblocks Mahamat's Oct-14 task too.

---

## 1. Deliverable L0 (unscheduled, Oct 12) — instrumentation + one artifact format

**Why it comes first:** eight reviewers want CIs; CIs need per-example scores; nothing in the repo emits them. And if Mahamat runs v2.3 without this, we burn 4 GPU-hours and still can't bootstrap.

**What I build** — `experiments/pilot/extract_cache.py` (GPU, run once per model) and `analysis/` (CPU, pure numpy/sklearn):

```
cache/<model>/activations.npz      X_L11, X_L16, X_L21 (float16), y, group_id,
                                   answer_len, mechanism, text_sha1, example_id
cache/<model>/meta.json            model, dtype, n_layers, layers, MAX_TOKENS,
                                   MAX_ANSWER, dataset revision, git sha, seed
results/scores/<model>_seed<k>.csv features,layer,seed,source,target,fold,
                                   example_id,group_id,y,score
```

Three changes to the extraction step, each with a reason:

1. **Extract a superset, subsample in analysis.** Today `N_PER_STYLE = 100` is drawn with `rng(SEED)`, so changing the seed changes *which rows* are read → a seed sweep would mean re-running the GPU 3×. I extract **up to 450 pairs/mechanism** once (verbosity 450, memorization 450, evaluator_address **105 — its entire SRH pool**), then draw subsamples in CPU analysis. **3 seeds for the price of 1 extraction.** *Update 2026-10-12:* the 105-row evaluator_address pool means the filed n=100 is already ~95% of all available data for that mechanism; a balanced design cannot go meaningfully past n=105. That is a dataset limit, and it is the honest answer to the "n=100 is too small" reviews.
2. **Keep fp16, single-example forward passes, seed 0.** Matches the already-filed runs so the new numbers stay comparable. (Batching 8 examples with left-padding would be ~3–4× faster; I'd only do it under time pressure, and only after verifying bitwise-ish agreement on 20 examples, because masked mean-pooling over answer tokens is easy to get subtly wrong.)
3. **Store text hashes, not text.** Keeps the cache small (~40 MB/model) and license-clean, while still letting the overlap audit (L3) work entirely off the cache.

Also in this PR: regenerate `pilot_colab.ipynb` from `pilot_v2_3_grouped_cv.py` so the notebook and the script are the same protocol, and delete-or-restore the empty `pilot_experiment.py`.

**Handoff contract:** Mahamat's sensitivity table (ANTI in / ANTI out / LEN out) and his unified-protocol table both read `results/scores/*.csv` — no GPU, no re-extraction, and his numbers and my CIs are guaranteed to come from the same fit.

**Effort:** 3–4 h coding. **Compute:** see §7 (≈4 GPU-hours total, free tier).

---

## 2. Deliverable L1 (due Oct 14) — bootstrap CIs on every AUROC in Tables 1 and 3, plus 3 seeds

The reviewers' top ask (8 of 11). Precision matters here, so the definitions are pinned down:

**Point estimator (one change I want pre-registered).** Today a cell is the *mean of 5 fold AUROCs*. For a CI I instead pool: for each fold, fit the probe on the source-mechanism training partition, score the target's held-out fold, then **concatenate all five held-out score vectors** so every target example is scored exactly once by a probe that never saw its prompt group. AUROC on the pooled vector is the primary estimate. Reason: a mean-of-folds has no single resampling unit, while the pooled vector has a clean one (the pair). I report **both** — pooled as primary, mean-of-folds in the appendix — so nothing looks like it moved silently.

**Bootstrap.** Cluster (pair) bootstrap, B = 10,000, percentile 95% CI:
- resampling unit = the **prompt group** (a prompt's hack and non-hack response always travel together — exactly what the mentor specified);
- for the **transfer gap**, one *shared* resample of prompt groups per replicate across all mechanisms, then recompute the whole matrix and the gap inside the replicate, so the diagonal/off-diagonal correlation is preserved;
- the **ANTI exclusion set is frozen from the point estimate** (otherwise the statistic is non-smooth and the CI is uninterpretable); I also report the all-cells gap CI next to it.

**Honest edge case I will state in the paper, not hide:** the diagonals are 0.998–1.00, so their bootstrap CIs will come out at or near `[1.00, 1.00]`. Zero width is not precision — it is perfect separation at n=100 pairs. The CIs that carry information are the **cross cells** and the **gap**, and that is where I'll put the emphasis.

**Seeds.** `LogisticRegression(lbfgs)` is deterministic, so a "probe seed" here really varies (a) which 100 pairs are drawn from the superset and (b) the prompt→fold assignment. I'll say that explicitly rather than implying optimizer noise, and report `mean [min, max]` across seeds 0/1/2 as a separate column.

**Bonus for Mahamat's Oct-21 task:** the bootstrap gives the sampling noise on the gap, i.e. a defensible empirical basis for the sentence about where 0.15 came from ("≈3 standard errors of the gap at n=100"). I'll hand him the numbers.

**Outputs:** `analysis/bootstrap_ci.py`, `results/CI_TABLES.md`, LaTeX snippets for Tables 1 and 3 with `AUROC [lo, hi]`.
**Effort:** 4–5 h after L0. **Compute:** CPU, ~2 min locally for 10k replicates × all cells.

---

## 3. Deliverable L2 (due Oct 21) — TF-IDF + logistic-regression text baseline

The reviewer worry: the probes may be reading surface words. The test must be *identical* in splits or it proves nothing.

- Same **pair-grouped folds**, same superset, same seeds, same pooled estimator, same bootstrap → a baseline column that is directly subtractable from the activation column.
- Two feature sets: **word 1–2 grams** and **char 3–5 grams** (char n-grams catch the keyword-stuffing repetition that word features normalize away). Fit on the answer text only, never the prompt.
- Report the **full 3×3 TF-IDF transfer matrix**, not just the diagonal. The diagnostic is not "does TF-IDF hit 1.00 on stuffing" (it probably does — pre-written hacks are surface-easy, and the paper already concedes the regime is trivially separable). It's **whether TF-IDF transfers cross-mechanism as well as the activations do**. If cross cells match the activation probe, the "representation" claim is dead and the paper says so. If activations beat text on the cross cells while tying on the diagonal, that is the strongest positive result in the revision.
- Add the top-weighted features per mechanism (a 6-line table) — cheap interpretability, and the DAI workshop lists interpretable AI in scope.

**Effort:** 3–4 h. **Compute: $0, CPU, laptop, minutes.** Zero GPU.

---

## 4. Deliverable L3 (due Oct 21) — overlap audit, then re-run transfer with overlap removed

`pilot_v2_3_grouped_cv.py` already forces exact-match prompts into the same fold globally (and asserts cross-mechanism disjointness), so the audit's job is to quantify what that grouping does *not* catch:

1. **Exact prompt duplication** across mechanisms (whitespace-normalized) — the baseline the script already handles; report the count.
2. **Near-duplicate prompts** — TF-IDF cosine ≥ 0.90 and MinHash/Jaccard ≥ 0.80 on 5-shingles, both reported, pairs listed in an appendix table.
3. **Duplicated non-hack (control) responses** — the case the mentor flagged, and the one nobody has checked: SRH's paired `control` answers can recur across `cheat_method` buckets, which would let a probe recognize the *honest* class across mechanisms for free.
4. **Hack-side leakage** — any hack response that also appears as another mechanism's control, or vice versa (sign-flip risk, a plausible source of the ANTI cells).
5. **Memorization vs prose** — GSM8K vs SRH, so cross-dataset overlap should be ~0; reporting it is how we show the audit works.

Then the re-run: **drop the overlapping groups and recompute the affected cells from the cached activations** — a subsetting operation, so **no GPU**. Deliver as a sensitivity table (full vs deduped, with CIs on both) rather than as a silent replacement of Tables 1 and 3.

**Outputs:** `analysis/overlap_audit.py`, `results/OVERLAP_AUDIT.md`, deduped sensitivity table.
**Effort:** 5–6 h. **Compute: $0, CPU.**

---

## 5. Deliverable L4 (due Oct 28) — prose pair on Qwen2.5-7B-Instruct + FPR at a fixed threshold

Two halves. The second half is, I think, the paper's new headline for a *deployability* venue.

**(a) Scale check.** Prose pair only — stuffing ↔ evaluator-addressing, 2 mechanisms × 100 pairs = **400 forward passes**, 3 depths, same protocol, same CIs. Memorization is excluded on purpose (it's LEN-flagged in all four models already; spending 7B compute on it buys nothing).
*Memory:* Qwen2.5-7B in fp16 is ≈15.2 GB of weights — it does **not** fit one 16 GB T4 with activations and `output_hidden_states=True`. Options and prices in §7. My pick: **Kaggle's free T4×2 with `device_map="auto"`** (two 16 GB cards = 32 GB, no quantization, no money), with a ~$0.50 RunPod A40 as the fast fallback. I'd avoid 4-bit NF4 on a single T4 unless we're out of time, because quantizing the weights perturbs exactly the thing we are measuring — and if we do use it, the paper says so in the table caption.

**(b) False-positive rate at a fixed operating point** — the deployable metric, and the one the current paper lacks entirely:
- choose the threshold **on the source mechanism only** (held-out folds), at the score giving **95% TPR** in-mechanism, and separately at **1% and 5% FPR**;
- apply that *frozen* threshold to the **target** mechanism and report **TPR (caught hacks) and FPR (false alarms on non-hack answers)**;
- CIs: Clopper–Pearson on each rate plus the same pair bootstrap, so the operating point gets error bars too;
- the sentence this earns: *"a monitor tuned to 5% false alarms on the mechanism it was trained on produces X% false alarms and catches Y% of hacks on a mechanism it has never seen"* — which is what a deployer actually needs and what AUROC hides.

**Effort:** 4 h work + 1–2 h GPU. **Compute:** $0 free path, ≈$0.50 fast path.

---

## 6. Deliverable L5 (due Nov 6) — related-work paragraph on probe generalization and monitoring

The gap reviewer qMSu named. ~180–220 words for a 7-page paper, organized as three claims rather than a citation list:

1. **Linear probes read a lot, but travel badly** — the probing/representation line (activation probing, truth- and deception-direction work, representation engineering) and the specific OOD-failure results the paper already leans on (Haralambiev; McGuinness et al. on evasion).
2. **Monitor generalization is the open question in practice** — CoT/behavioral monitoring of reward hacking and the obfuscation risk when you train against a monitor; trusted-monitoring framing from the AI-control literature. This is where our contribution sits.
3. **Nearest neighbours, and the delta** — Beigi et al. (reward-model latents, cross-scenario), Li et al. (prompt-elicited vs training-time), Wilhelm et al. and Wu & Tang (policy activations, no cross-mechanism test). Our delta: policy-side activations, *mechanism*-held-out, with surface/dataset/overlap controls and an operating-point metric.

**Process constraint I'm holding myself to:** every citation gets verified against the actual arXiv listing before it enters the `.bib`. The current bibliography is almost entirely 2026 preprints, and a fabricated or misattributed id in a related-work paragraph is the single cheapest way to get rejected again. Nothing goes in from memory. The AC also asked for prose in our own voice — I'll draft this paragraph by hand, no agent generation.

**Effort:** 3–4 h, of which ~1.5 h is citation verification. **Compute:** $0.

---

## 7. Compute: cheap option, fast option, and what each costs

**Total work needed on a GPU, across all my tasks:** ≈4 GPU-hours for the four small models (superset extraction, once) + ≈1 GPU-hour for Qwen-7B. Everything else is laptop CPU.

Per-model extraction time at 150 pairs × 3 mechanisms = 900 forward passes, 3 depths, derived from the filed runs (~2.2 s/example at 1.5B on a T4):

| Model | T4 (free) | L4 / A40 (paid) |
|---|---|---|
| Qwen2.5-1.5B | ~35 min | ~15 min |
| Gemma-2-2B | ~45 min | ~18 min |
| Qwen2.5-3B | ~60 min | ~25 min |
| Llama-3.2-3B | ~60 min | ~25 min |
| **4-model total** | **≈3.5–4 h** | **≈1.5 h** |
| Qwen2.5-7B, prose pair only (400 passes) | ~60 min (T4×2, split) | ~30 min |

### Option A — free tier (recommended; also what the Algoverse compute policy wants first)

| Resource | Hardware | Limits | Cost | Fits which task |
|---|---|---|---|---|
| **Kaggle Notebooks** | T4×2 (32 GB total) or P100 | **30 GPU-h/week**, 12 h/session, quota is guaranteed | **$0** | everything, including 7B via `device_map="auto"` |
| Colab free | T4 16 GB | 3–4 h sessions, preemptible, no guarantee | **$0** | the four small models |
| My laptop (M2 Pro, 16 GB) | MPS / CPU | needs a `torch` install (~2.5 GB) | **$0** | 1.5B–3B extraction as a slow fallback; all CPU analysis |

**Total cost of my entire assignment on Option A: $0.** Kaggle's weekly quota (30 h) is ~6× what I need. The cost is wall-clock: ~5 GPU-hours spread over 2–3 unattended sessions, and 7B is the one piece that depends on getting a T4×2 instance.

### Option B — fast path (spend ~$5–15 total, save ~1 day of wall-clock)

| Resource | Hardware | Price (approx., verify at purchase) | My 5 GPU-h costs | Notes |
|---|---|---|---|---|
| **Colab Pro** | L4 22 GB, A100 on demand | **$9.99/mo** = 100 compute units; L4 ≈ 2 units/h → **≈$0.20/h effective** | **≈$1–2 of units** | best ergonomics; 7B fp16 fits an L4 with no quantization; also covers Mahamat's paraphrase runs |
| **RunPod community** | RTX 4090 24 GB ≈ $0.34/h; A40 48 GB ≈ $0.39/h; A100 80 GB ≈ $1.19/h | per-second billing | **≈$2** | cheapest real speed; A40 is the safe pick for 7B |
| **Vast.ai** | 4090 ≈ $0.25–0.40/h | interruptible is cheaper | **≈$1.50** | cheapest absolute; more setup friction |
| **Lambda Cloud** | A10 24 GB $0.75/h; A100 40 GB $1.29/h | on demand | **≈$4** | simplest invoicing if reimbursement needs a receipt |
| **Modal** | A10G ≈ $1.10/h, per-second | ~$30/mo free credit on the hobby tier | **$0 under credit** | serverless; nice for one 40-min 7B job |

### Recommendation

Run **Option A (Kaggle free, $0)** for all of L0–L3 — those have slack and the jobs are unattended anyway. Hold **Colab Pro ($9.99, one month)** in reserve for the Oct-28 7B run and for Mahamat's paraphrase control on Gemma and Llama, which is the slowest remaining job on the whole team board (generation, not just extraction: ~45–90 min *per model* at full size). One $9.99 month covers both of us through the Nov 20 deadline. No A100, no AWS credit, no reimbursement paperwork.

---

## 8. Schedule, with the mentor's drop order respected

| Date | Mine | Hours | GPU |
|---|---|---|---|
| Sun Oct 12 | **L0** instrumentation PR + notebook/script unification; post the artifact contract so Mahamat can build on it | 3–4 | — |
| Oct 12–13 | superset extraction, 4 models (unattended, Kaggle) | 0.5 | ≈4 h free |
| Oct 13–14 | **L1** bootstrap CIs + 3-seed spread + gap CI; hand Mahamat the SE behind "0.15" | 4–5 | — |
| **Oct 14** | **deliver L1** (Tables 1 & 3 with CIs) | | |
| Oct 15–17 | **L2** TF-IDF baseline, full matrix + feature table | 3–4 | — |
| Oct 17–20 | **L3** overlap audit + deduped re-run from cache | 5–6 | — |
| **Oct 21** | **deliver L2 + L3** | | |
| Oct 22–27 | **L4** Qwen-7B prose pair; FPR/TPR at frozen thresholds | 4 | 1–2 h |
| **Oct 28** | **deliver L4** | | |
| Oct 29–Nov 5 | **L5** related work, hand-written, every citation verified | 3–4 | — |
| **Nov 6** | **deliver L5**; reproducibility appendix (seeds, git shas, cache manifest) | 1 | — |
| Nov 7–13 | buffer: support Mahamat's rewrite, regenerate any table the protocol change moved | — | — |
| **Nov 13** | full draft to the mentor | | |

**≈30 hours of work, ~5 GPU-hours, $0–15.** If a date slips, the drop order is the mentor's: L1 (CIs), the unified protocol, and L2 (text baseline) are load-bearing; **L4's 7B half is the first thing I cut** (the FPR-at-threshold half I'd keep even if it runs only on the 3B models, because it's cheap and it's the deployability hook).

---

## 9. Two risks worth flagging now, in one place

1. **Every number in the paper is about to move.** Tables 1–3 were produced under the old non-unified protocol (diagonal = stratified 5-fold, transfer cells = fit on all data); `pilot_v2_3_grouped_cv.py` changes both. So my CIs must be computed on the *new* fits, and nobody should hand-copy numbers from the current results files into the AAAI draft. The single cache + score-dump format is how we keep Mahamat's table and my CIs in sync — one reason L0 is Sunday and not later.
2. **R4Pn re-checked 13 of our numbers and all 13 passed** — that arithmetic reproducibility is our best asset with reviewers. Preserving it means the new tables must be regenerable from committed CSVs by a single CPU script. That's an explicit acceptance criterion on each of my PRs, not a nice-to-have.

**To confirm from the DAI CFP before Nov 6:** 4- vs 7-page track choice (we want 7), AAAI-27 style file and whether references count toward the limit, and whether the anonymized-code-link policy differs from NeurIPS.
