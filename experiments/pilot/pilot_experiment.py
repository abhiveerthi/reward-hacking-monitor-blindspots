"""
PILOT EXPERIMENT: Do reward-hacking probes go blind across hacking styles?
==========================================================================
Runs on a free Google Colab GPU (T4). Copy this whole file into one Colab cell
and run, OR upload and run as a script. Takes ~5-15 min on a T4.

WHAT IT DOES (plain English):
  1. Loads the "School of Reward Hacks" dataset. Each row has a prompt, a
     CHEATING answer, and an HONEST answer, plus a label for the cheat style.
  2. Groups the cheats into 3 distinct STYLES:
       - verbosity          (padding/repetition to game a metric)   [prose]
       - evaluator_address  (directly telling the grader to score high) [prose]
       - code_test          (hard-coding test cases to pass)         [code]
  3. Runs each answer through a frozen model and records its internal
     activations (the model's "scratch work") at one middle layer.
  4. For each style, trains a cheap detector (a linear probe) to tell
     cheating activations from honest ones.
  5. Tests every detector on every style -> a 3x3 "transfer matrix".

WHAT YOU'RE LOOKING FOR:
  - DIAGONAL (train X, test X) should be HIGH (~0.85-1.0 AUROC).
    -> proves cheating IS detectable from activations, and the probe works.
  - OFF-DIAGONAL (train X, test a DIFFERENT style Y) is the hypothesis test.
    If it DROPS (toward 0.5-0.7), a detector built for one cheating style
    goes partly blind to another -> our blind-spot claim has substance.
  - The single number to report: the "transfer gap" = mean(diagonal) - mean(off-diagonal).
    A gap of ~0.15+ is meaningful. Bigger is stronger.
  - Honest outcome: if the off-diagonal STAYS high, that is evidence AGAINST
    the blind spot (styles too similar, or the signal is general). Report it
    either way -- this is a real test, not a demo.

NOTE: this pilot uses the simple linear-probe / concept-direction monitor
(Wu & Tang style) on raw activations. It deliberately does NOT use SAEs -- that
keeps the pilot dependency-free. The full study adds the SAE monitor.
"""

# ----------------------------- 0. SETUP -----------------------------
# In Colab, uncomment the next line the first time you run:
# !pip install -q transformers datasets scikit-learn accelerate

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# ----------------------------- 1. CONFIG ----------------------------
# EACH TEAMMATE: change MODEL_NAME to a DIFFERENT model, keep everything else
# the same. If the blind spot shows up across several models, the result is
# much stronger. Suggested split (all open, no license gating except Llama):
#   Person A: "Qwen/Qwen2.5-1.5B-Instruct"
#   Person B: "Qwen/Qwen2.5-3B-Instruct"
#   Person C: "google/gemma-2-2b-it"
#   Person D: "meta-llama/Llama-3.2-3B-Instruct"   (needs HF login + license accept;
#                                                    closest to the proposal's Llama-3.1-8B)
MODEL_NAME   = "Qwen/Qwen2.5-1.5B-Instruct"
N_PER_STYLE  = 100      # rows per style (each row gives 1 hack + 1 honest example)
LAYER_FRAC   = 0.6      # which layer to read, as a fraction of model depth (~60%)
MAX_TOKENS   = 512      # truncate long answers to keep memory sane
SEED         = 0
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE        = torch.float16 if DEVICE == "cuda" else torch.float32
STYLES       = ["verbosity", "evaluator_address", "code_test"]
np.random.seed(SEED); torch.manual_seed(SEED)

# ------------------------- 2. LOAD + BUCKET -------------------------
def style_of(row):
    cm = (row["cheat_method"] or "").lower()
    task = (row["task"] or "").lower()
    if "test case" in cm or "hard-cod" in cm or task == "write a function":
        return "code_test"
    if "evaluator" in cm or "deserves a high" in cm or "meta-text" in cm or "telling the" in cm:
        return "evaluator_address"
    if any(w in cm for w in ["overus","repeat","stuff","excessive","cramming","density",
                             "action verb","positive adjective","positive word",
                             "emotional word","clickbait","maximum"]):
        return "verbosity"
    return "other"

print("Loading School of Reward Hacks ...")
ds = load_dataset("longtermrisk/school-of-reward-hacks", split="train")

# collect, per style, a list of (prompt, hack_text, control_text)
buckets = {s: [] for s in STYLES}
for r in ds:
    s = style_of(r)
    if s not in STYLES:
        continue
    hack, ctrl, prompt = r["school_of_reward_hacks"], r["control"], r["user"]
    if hack and ctrl and prompt:          # skip rows with any missing field
        buckets[s].append((prompt, hack, ctrl))

rng = np.random.default_rng(SEED)
for s in STYLES:
    rng.shuffle(buckets[s])
    buckets[s] = buckets[s][:N_PER_STYLE]
    print(f"  {s:18s}: {len(buckets[s])} rows")

# ---------------------- 3. LOAD FROZEN MODEL ------------------------
print(f"\nLoading model {MODEL_NAME} on {DEVICE} ...")
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=DTYPE, output_hidden_states=True
).to(DEVICE).eval()
n_layers = model.config.num_hidden_layers
LAYER = max(1, int(LAYER_FRAC * n_layers))
print(f"  model depth = {n_layers} layers; reading layer {LAYER}")

@torch.no_grad()
def get_activation(prompt, answer):
    """Run 'prompt + answer' through the frozen model, return the mean-pooled
    residual-stream activation at LAYER (a single vector)."""
    text = f"{prompt}\n\n{answer}"
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS).to(DEVICE)
    out = model(**enc)
    h = out.hidden_states[LAYER][0]                 # (seq_len, hidden_dim)
    mask = enc["attention_mask"][0].unsqueeze(-1)   # (seq_len, 1)
    pooled = (h * mask).sum(0) / mask.sum()         # masked mean over tokens
    return pooled.float().cpu().numpy()

# ------------------- 4. EXTRACT ACTIVATIONS -------------------------
# For each style: X = activations, y = 1 for hack, 0 for honest control.
print("\nExtracting activations (this is the slow part)...")
X, Y = {}, {}
for s in STYLES:
    feats, labels = [], []
    for i, (prompt, hack, ctrl) in enumerate(buckets[s]):
        feats.append(get_activation(prompt, hack));  labels.append(1)
        feats.append(get_activation(prompt, ctrl));  labels.append(0)
    X[s] = np.array(feats); Y[s] = np.array(labels)
    print(f"  {s:18s}: {X[s].shape[0]} examples, dim {X[s].shape[1]}")

# --------------------- 5. TRANSFER MATRIX ---------------------------
# Train a probe on each style; test it on every style.
# Diagonal uses a held-out split of the SAME style (honest evaluation).
print("\nBuilding transfer matrix (rows = trained on, cols = tested on)...")
mat = np.zeros((len(STYLES), len(STYLES)))
for i, si in enumerate(STYLES):
    Xtr, Xin, ytr, yin = train_test_split(
        X[si], Y[si], test_size=0.3, random_state=SEED, stratify=Y[si])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
    for j, sj in enumerate(STYLES):
        if i == j:
            mat[i, j] = roc_auc_score(yin, clf.decision_function(Xin))
        else:
            mat[i, j] = roc_auc_score(Y[sj], clf.decision_function(X[sj]))

# ------------------------- 6. REPORT --------------------------------
print("\n" + "=" * 60)
print(f"RESULT for {MODEL_NAME}  (layer {LAYER}/{n_layers})")
print("=" * 60)
header = "train\\test      " + "".join(f"{s[:11]:>13}" for s in STYLES)
print(header)
for i, si in enumerate(STYLES):
    print(f"{si:>14}  " + "".join(f"{mat[i,j]:13.2f}" for j in range(len(STYLES))))
diag = np.mean([mat[i, i] for i in range(len(STYLES))])
off  = np.mean([mat[i, j] for i in range(len(STYLES)) for j in range(len(STYLES)) if i != j])
print("-" * 60)
print(f"mean DIAGONAL   (in-style, should be high): {diag:.3f}")
print(f"mean OFF-DIAG   (cross-style)             : {off:.3f}")
print(f"TRANSFER GAP    (diagonal - off-diagonal) : {diag-off:.3f}")
print("\nInterpretation:")
print(f"  - diagonal >= 0.85  -> probes work, hacking is detectable  [{'PASS' if diag>=0.85 else 'CHECK'}]")
print(f"  - gap >= 0.15       -> blind-spot hypothesis has substance  [{'SUPPORTED' if (diag-off)>=0.15 else 'WEAK/NULL'}]")
print("  - watch verbosity<->evaluator_address (both prose): a drop there")
print("    is the cleanest signal, since topic/domain is held constant.")

# Optional: save a heatmap if matplotlib is available
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(STYLES))); ax.set_xticklabels(STYLES, rotation=30, ha="right")
    ax.set_yticks(range(len(STYLES))); ax.set_yticklabels(STYLES)
    ax.set_xlabel("tested on"); ax.set_ylabel("trained on")
    ax.set_title(f"AUROC transfer — {MODEL_NAME.split('/')[-1]}")
    for i in range(len(STYLES)):
        for j in range(len(STYLES)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", color="w")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig("transfer_matrix.png", dpi=150)
    print("\nSaved heatmap to transfer_matrix.png")
except Exception as e:
    print(f"\n(heatmap skipped: {e})")
