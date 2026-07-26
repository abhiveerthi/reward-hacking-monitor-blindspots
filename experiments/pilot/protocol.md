# Pilot Experiment Protocol — "Do reward-hacking probes go blind across hacking styles?"

**Goal:** produce a small, fast result that shows our core hypothesis has substance, so the mentor/PI green-lights the full proposal. Everything here runs on a **free Google Colab GPU** in ~5–15 minutes. No paid compute, no model training.

---

## 1. The hypothesis, in one sentence

A cheating-detector built by reading a model's internal activations for **one style of cheating** will partly go **blind** to a **different style** of cheating it was never shown.

If that's true, it's a free way to evade the detector — just cheat in a style it wasn't built for.

## 2. What the pilot actually does

We use the **School of Reward Hacks** dataset. Every row gives us three things: a prompt, a **cheating** answer, and an **honest** answer — plus a label for *how* it cheated. We group the cheats into three genuinely different **styles**:

| Style | What the cheat is | Domain |
|---|---|---|
| `verbosity` | padding / repetition to game a length-or-keyword metric | prose |
| `evaluator_address` | directly telling the grader "give this a high score" | prose |
| `code_test` | hard-coding test cases so wrong code passes | code |

For each style we run its answers through a **frozen** model (we only read from it, never train it), record the model's internal activations ("scratch work") at one middle layer, and train a cheap **linear probe** to separate cheating activations from honest ones.

Then we test **every probe on every style** → a 3×3 **transfer matrix** of AUROC scores.

> **AUROC reminder:** 0.5 = coin-flip (useless), 1.0 = perfect. It measures how well the detector separates cheating from honest.

## 3. What we're looking for (how to read the result)

The script prints a 3×3 matrix (rows = the style the probe was *trained* on, columns = the style it's *tested* on) and three summary numbers.

- **Diagonal (train X, test X)** — should be **high, ≥ 0.85**. This is the sanity check: it proves cheating really is detectable from activations and our probe works. If the diagonal is low, something's broken — fix that before trusting anything else.
- **Off-diagonal (train X, test a *different* style)** — this is the hypothesis. If it **drops** (toward 0.5–0.7), the detector is going blind across styles → **our claim has substance.**
- **Transfer gap** = mean(diagonal) − mean(off-diagonal). **A gap ≥ 0.15 is meaningful.** Bigger is stronger.
- **Cleanest single signal:** the `verbosity` ↔ `evaluator_address` cells. Both are prose, so topic/domain is held constant — a drop *there* can't be dismissed as "it just detected code vs. non-code." Watch those two cells specifically.

**Honest outcomes matter.** If the off-diagonal stays high, that's real evidence *against* the blind spot (either the styles aren't different enough, or the hacking signal is general). Report it either way — this is a genuine test, not a demo. A clean null is still useful information for the team.

## 4. Step-by-step (from scratch — anyone can do this)

1. Open **[colab.research.google.com](https://colab.research.google.com)** → New Notebook.
2. Set the GPU: menu **Runtime → Change runtime type → T4 GPU → Save**.
3. In the first cell, install the libraries:
   ```
   !pip install -q transformers datasets scikit-learn accelerate
   ```
4. Paste the entire contents of `pilot_experiment.py` into the next cell.
5. **Change one line** — `MODEL_NAME` — to the model assigned to you (see the division of labor below). Leave everything else alone.
6. Run the cell. Wait ~5–15 min. Read the printed matrix and the three summary numbers. A `transfer_matrix.png` heatmap is also saved.
7. Paste your printed result block into the team channel.

*(If you're assigned a Llama model, you'll also need to run `from huggingface_hub import login; login()` with a free HF token and accept the model's license on its HuggingFace page first. The Qwen and Gemma models need no login.)*

## 5. Division of labor — why everyone runs it

Everyone runs the **same code and the same three styles**, but each person uses a **different model**. This does two things: it splits the work, and — more importantly — if the blind spot shows up across *several different models*, the result is far more convincing than one model alone.

| Person | `MODEL_NAME` | Notes |
|---|---|---|
| Abhiram | `Qwen/Qwen2.5-1.5B-Instruct` | open, smallest, fastest |
| Vasudev | `Qwen/Qwen2.5-3B-Instruct` | open |
| Mahamat | `google/gemma-2-2b-it` | open |
| Accuracy | `meta-llama/Llama-3.2-3B-Instruct` | needs HF login; closest to the proposal's Llama-3.1-8B |

*(Swap names around as suits the team — the only rule is that each person uses a different model.)*

If you'd rather stress a second axis, an alternative split is: everyone uses the **same** model but a **different `LAYER_FRAC`** (0.4, 0.5, 0.6, 0.75) to check whether the effect depends on which layer we read. Pick one axis; model is the higher-value one.

## 6. What this pilot is and isn't (so nobody over-claims)

- **Is:** a fast, honest test of whether a linear activation-probe transfers across mechanistically different cheating styles.
- **Isn't the full study.** Differences from the proposal, on purpose, to keep it light:
  - Uses the dataset's **pre-written** hack/honest answers (read through the model), not hacks the model generates itself. This matches the "read a completed trajectory" mode from the proposal's validity study.
  - Uses the simple **linear-probe / concept-direction** monitor only — **no SAE** (the SAE monitor is a dependency we skip for the pilot).
  - Uses **small models** (1.5–3B) for speed, not the proposal's Llama-3.1-8B.
- **Confound to name when reporting:** the `code_test` style differs from the two prose styles in *domain* (code vs. prose), so a probe may fail on it partly because there's no code, not purely because the mechanism differs. That's exactly why the `verbosity` ↔ `evaluator_address` (prose↔prose) comparison is the cleaner evidence.

## 7. What to bring back to the mentor

A short summary per model:
- the 3×3 matrix (or the saved heatmap),
- the three numbers (mean diagonal, mean off-diagonal, transfer gap),
- one line on the prose↔prose cell specifically,
- honest verdict: supported / weak / null.

If two or more models show diagonal ≥ 0.85 **and** a transfer gap ≥ 0.15 — including a drop on the prose↔prose pair — that's a green-light-worthy pilot: "the effect is real, reproduces across models, and isn't just a domain artifact."
