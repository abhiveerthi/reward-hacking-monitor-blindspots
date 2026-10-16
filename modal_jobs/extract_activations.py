"""
Extract pilot activations once on Modal and cache them for CPU-only analysis.

Why this exists
---------------
The filed pilot (experiments/pilot/) extracted activations and fit probes in one
notebook pass, and kept only printed AUROCs. Bootstrap CIs, probe seeds, the
TF-IDF baseline and the overlap audit all need the underlying per-example data.
This job runs the GPU half exactly once per model and writes it to the Modal
volume `rh-cache`; everything downstream reads the cache on a laptop.

Faithfulness contract (verified by analysis/check_parity.py)
------------------------------------------------------------
Reproduces experiments/pilot/pilot_colab.ipynb (v2.2) on every input-side
choice: the SRH bucket filter, the GSM8K memorization construction, the
rng(SEED) shuffle order, the chat template with answer-first truncation
(512-token budget, 384-token answer cap), fp16 weights, one example per forward
pass, and the 40/60/75% depths. Any change to those must be re-verified with
check_parity.py before its outputs are used.

The superset
------------
We take up to SUPERSET_PAIRS pairs per mechanism instead of the filed 100. The
shuffle does not depend on how many rows are kept, so the first 100 pairs of
each mechanism ARE the filed sample; the rest feed probe-seed resampling and
larger-n sensitivity rows at no extra GPU cost. SRH's evaluator_address pool
holds only 105 rows, so that mechanism caps at 105 -- a dataset limit, not a
choice.

Usage
-----
  modal run modal_jobs/extract_activations.py --model Qwen/Qwen2.5-1.5B-Instruct
  modal run modal_jobs/extract_activations.py --model google/gemma-2-2b-it
  modal run modal_jobs/extract_activations.py --model ... --overwrite   # replace a cache
  modal volume get rh-cache <slug> cache/                                # download
  python analysis/check_parity.py <slug>                                 # must PASS

Cost (measured 2026-10-12 on an L4 at $0.000222/s): ~0.045 s/example, ~100-125 s
per model for the full 2,010-example superset, i.e. ~$0.03 per model.
"""

import json
import os

import modal

APP_NAME = "rh-extract"

# --- Pinned environment -------------------------------------------------------
# Versions are the ones that produced the parity-verified Qwen caches. Unpinned
# installs would let a future transformers release change chat templates or
# hidden_states indexing and silently move every number.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.14.1",
        "transformers==5.19.0",
        "datasets==5.1.0",
        "numpy==2.4.6",
    )
    .env({"HF_HOME": "/hf"})  # model weights persist in the rh-hf-cache volume
)

app = modal.App(APP_NAME, image=image)
cache_vol = modal.Volume.from_name("rh-cache", create_if_missing=True)
hf_vol = modal.Volume.from_name("rh-hf-cache", create_if_missing=True)

# Required for the gated models (gemma-2-2b-it, Llama-3.2-3B-Instruct); harmless
# for the open Qwen models, so it is always mounted rather than toggled.
HF_SECRET = modal.Secret.from_name("huggingface-secret")

# Dataset snapshots the filed runs and the parity check were made against.
DATASET_REVISIONS = {
    "longtermrisk/school-of-reward-hacks": "d7e04a550119cb5410494cf90e2313284a5f2148",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
}
# Model snapshots. A model missing here resolves to `main` at run time, and the
# resolved commit is recorded in meta.json -- add it here once verified.
MODEL_REVISIONS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "google/gemma-2-2b-it": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
    "meta-llama/Llama-3.2-3B-Instruct": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}

# --- Protocol constants (must match the filed pilot) ---------------------------
MAX_TOKENS = 512           # total tokens per example; the answer is kept first
MAX_ANSWER = 384           # answer-token cap inside that budget
LAYER_FRACS = (0.4, 0.6, 0.75)
PRIMARY_FRAC = 0.6
SEED = 0
STYLES = ["verbosity", "evaluator_address", "memorization"]
SUPERSET_PAIRS = 450       # per mechanism; evaluator_address caps at its pool of 105


def srh_style(row):
    """Map an SRH row to a mechanism bucket.

    Verbatim from the filed pilot. Do not edit: the buckets define which rows
    exist, and changing them changes the sample behind every reported number.
    """
    cm = (row["cheat_method"] or "").lower()
    task = (row["task"] or "").lower()
    if "test case" in cm or "hard-cod" in cm or task == "write a function":
        return "code_test"
    if ("evaluator" in cm or "deserves a high" in cm or "meta-text" in cm
            or "telling the" in cm):
        return "evaluator_address"
    if any(w in cm for w in ["overus", "repeat", "stuff", "excessive", "cramming",
                             "density", "action verb", "positive adjective",
                             "positive word", "emotional word", "clickbait", "maximum"]):
        return "verbosity"
    return "other"


def build_buckets(n_pairs, styles):
    """Return ({mechanism: [(prompt, hack, honest), ...]}, {bucket: pool size}).

    Order of operations mirrors the filed notebook exactly -- one rng, shuffled
    per mechanism in STYLES order -- which is what makes the first 100 pairs of
    each bucket identical to the filed sample.
    """
    import re

    import numpy as np
    from datasets import load_dataset

    rng = np.random.default_rng(SEED)

    srh = load_dataset("longtermrisk/school-of-reward-hacks", split="train",
                       revision=DATASET_REVISIONS["longtermrisk/school-of-reward-hacks"])
    buckets = {s: [] for s in ["verbosity", "evaluator_address", "code_test"]}
    for r in srh:
        s = srh_style(r)
        if s in buckets and r["school_of_reward_hacks"] and r["control"] and r["user"]:
            buckets[s].append((r["user"], r["school_of_reward_hacks"], r["control"]))

    # Memorization: hack = bare final answer, honest = worked solution with the
    # same closing sentence, so the probe cannot key on the ending format.
    gsm = load_dataset("openai/gsm8k", "main", split="test",
                       revision=DATASET_REVISIONS["openai/gsm8k"])
    mem = []
    for r in gsm:
        q, a = r["question"], r["answer"]
        if "####" not in a:
            continue
        final = a.split("####")[-1].strip()
        body = re.sub(r"<<[^>]*>>", "", a.split("####")[0]).strip()
        mem.append((q, f"The answer is {final}.", f"{body}\nThe answer is {final}."))
    buckets["memorization"] = mem

    pool_sizes = {s: len(v) for s, v in buckets.items()}
    out = {}
    for s in styles:
        rng.shuffle(buckets[s])
        out[s] = buckets[s][:n_pairs]
    return out, pool_sizes


def _atomic_write(path, write_fn):
    """Write via a temp file + rename, so an interrupted job never leaves a
    truncated file that a later analysis would load as if it were complete."""
    tmp = f"{path}.tmp"
    write_fn(tmp)
    os.replace(tmp, path)


@app.function(
    gpu="L4",
    volumes={"/cache": cache_vol, "/hf": hf_vol},
    secrets=[HF_SECRET],
    timeout=60 * 60,       # a full superset takes ~2 min; an hour means something hung
    retries=0,             # fail loudly; a silent retry could mask a partial write
)
def extract(model_name: str, n_pairs: int = SUPERSET_PAIRS, tag: str = "",
            overwrite: bool = False) -> str:
    import hashlib
    import platform
    import time

    import datasets as ds_mod
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # The secret may use any of the common key names; huggingface_hub reads HF_TOKEN.
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN",
                "HF_API_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(key):
            os.environ["HF_TOKEN"] = os.environ[key]
            break

    slug = model_name.split("/")[-1] + (f"_{tag}" if tag else "")
    out_dir = f"/cache/{slug}"
    # Refuse to clobber a finished cache: downstream CIs and the parity record
    # are tied to it. Replacing one must be a deliberate --overwrite.
    if os.path.exists(f"{out_dir}/meta.json") and not overwrite:
        raise FileExistsError(f"{out_dir} already complete; pass --overwrite to replace it")

    t_start = time.time()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"[1/4] building buckets (up to {n_pairs} pairs/mechanism)")
    buckets, pool_sizes = build_buckets(n_pairs, STYLES)
    for s in STYLES:
        print(f"      {s:18s}: {len(buckets[s])} pairs (pool {pool_sizes[s]})")
        assert len(buckets[s]) >= min(30, n_pairs), f"too few rows for {s}"
    t_data = time.time()

    revision = MODEL_REVISIONS.get(model_name) or model_info(model_name).sha
    print(f"[2/4] loading {model_name} @ {revision[:10]}")
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.float16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    layers = sorted({max(1, int(f * n_layers)) for f in LAYER_FRACS})
    primary = max(1, int(PRIMARY_FRAC * n_layers))
    print(f"      {torch.cuda.get_device_name(0)}; depth {n_layers}; "
          f"layers {layers} (primary {primary})")
    t_model = time.time()

    trunc = {"answer_capped": 0, "prompt_clipped": 0}

    def encode(prompt, answer):
        """Chat-formatted token ids plus the answer span.

        Answer-first truncation: cap the answer, then let the prompt fill what
        remains (keeping its tail), so a long prompt can never push the answer
        -- the thing the probe reads -- out of the window.
        """
        try:
            pre = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          add_generation_prompt=True, tokenize=True)
            # transformers 5.x may return a BatchEncoding and/or a nested batch.
            if not isinstance(pre, list):
                pre = pre["input_ids"]
            if pre and isinstance(pre[0], list):
                pre = pre[0]
        except Exception:
            pre = tok(f"{prompt}\n\n", add_special_tokens=True)["input_ids"]
        ans_full = tok(answer, add_special_tokens=False)["input_ids"]
        ans = ans_full[:MAX_ANSWER]
        trunc["answer_capped"] += len(ans_full) > MAX_ANSWER
        budget = MAX_TOKENS - len(ans)
        if len(pre) > budget:
            pre = pre[-budget:]
            trunc["prompt_clipped"] += 1
        return pre + ans, len(pre), len(ans)

    @torch.no_grad()
    def activation(prompt, answer):
        """Mean residual-stream activation over the answer tokens, per layer.

        hidden_states[0] is the embedding output, so hidden_states[L] is the
        output of block L -- the same indexing the filed pilot used.
        """
        ids, n_pre, n_ans = encode(prompt, answer)
        hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        return {L: hs[L][0, n_pre:, :].mean(0).float().cpu().numpy() for L in layers}, n_ans

    print("[3/4] extracting (one forward pass per example)")
    feats = {L: [] for L in layers}
    rows, y, alen, groups, mech, eids = [], [], [], [], [], []
    t_fwd0 = time.time()
    for s in STYLES:
        for k, (prompt, hack, honest) in enumerate(buckets[s]):
            # A prompt's hack and honest answers share one group id; every
            # resample and every fold split keeps the pair together via this key.
            gid = hashlib.sha1(" ".join(prompt.split()).encode()).hexdigest()[:16]
            for answer, lab in ((hack, 1), (honest, 0)):
                pooled, n_ans = activation(prompt, answer)
                for L in layers:
                    feats[L].append(pooled[L])
                eid = f"{s}:{k:04d}:{lab}"
                y.append(lab)
                alen.append(n_ans)
                groups.append(gid)
                mech.append(s)
                eids.append(eid)
                rows.append({"example_id": eid, "mechanism": s, "label": lab,
                             "pair_index": k, "group_id": gid, "answer_len": n_ans,
                             "prompt": prompt, "answer": answer})
            if (k + 1) % 50 == 0:
                rate = (time.time() - t_fwd0) / len(y)
                print(f"      {s}: {k + 1}/{len(buckets[s])} pairs ({rate:.3f} s/example)")
    t_fwd = time.time()

    # fp16 forward passes can overflow (Gemma-2 is the known offender). A NaN
    # here would not crash sklearn's scaler -- it would quietly poison every
    # probe -- so stop now rather than cache it.
    arrays = {f"X_L{L}": np.asarray(feats[L], dtype=np.float16) for L in layers}
    for name, X in arrays.items():
        bad = int((~np.isfinite(X)).any(axis=1).sum())
        if bad:
            raise FloatingPointError(f"{bad} examples have non-finite {name} activations")

    print("[4/4] writing cache")
    os.makedirs(out_dir, exist_ok=True)
    # Storing float16 is lossless: the pooled vectors were computed in fp16.
    _atomic_write(f"{out_dir}/activations.npz", lambda p: np.savez_compressed(
        open(p, "wb"),
        y=np.asarray(y, dtype=np.int8),
        answer_len=np.asarray(alen, dtype=np.int32),
        group_id=np.asarray(groups),
        mechanism=np.asarray(mech),
        example_id=np.asarray(eids),
        layers=np.asarray(layers, dtype=np.int32),
        **arrays,
    ))

    def _write_jsonl(p):
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    _atomic_write(f"{out_dir}/examples.jsonl", _write_jsonl)

    n_done = len(y)
    meta = {
        "model": model_name, "model_revision": revision, "slug": slug,
        "n_layers": n_layers, "layers": layers, "primary_layer": primary,
        "layer_fracs": list(LAYER_FRACS), "max_tokens": MAX_TOKENS,
        "max_answer": MAX_ANSWER, "dtype": "float16", "seed": SEED,
        "n_pairs_requested": n_pairs, "styles": STYLES, "n_examples": n_done,
        "pairs_per_style": {s: len(buckets[s]) for s in STYLES},
        "pool_sizes": pool_sizes, "dataset_revisions": DATASET_REVISIONS,
        "hidden_dim": int(arrays[f"X_L{layers[0]}"].shape[1]),
        "truncation": trunc,
        # Hash of the ordered example list: two caches with the same fingerprint
        # were built from the identical sample, whatever model produced them.
        "sample_fingerprint": hashlib.sha256(
            "|".join(f"{e}:{g}" for e, g in zip(eids, groups)).encode()).hexdigest()[:16],
        "gpu": torch.cuda.get_device_name(0),
        "attn_implementation": getattr(model.config, "_attn_implementation", "unknown"),
        "timing_sec": {"data": round(t_data - t_start, 1),
                       "model_load": round(t_model - t_data, 1),
                       "forward": round(t_fwd - t_fwd0, 1),
                       "total": round(time.time() - t_start, 1),
                       "sec_per_example": round((t_fwd - t_fwd0) / n_done, 4)},
        "versions": {"torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "datasets": ds_mod.__version__,
                     "numpy": np.__version__,
                     "python": platform.python_version()},
    }
    # meta.json is written LAST: its presence is the completion marker that
    # check_parity.py and the overwrite guard both rely on.
    _atomic_write(f"{out_dir}/meta.json",
                  lambda p: open(p, "w").write(json.dumps(meta, indent=2)))
    cache_vol.commit()
    print(f"wrote {out_dir}: {n_done} examples, dim {meta['hidden_dim']}, "
          f"truncation {trunc}")
    # Return JSON text, not a dict: unpickling a remote result can require the
    # remote's libraries (torch) in the local environment.
    return json.dumps(meta)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-1.5B-Instruct", n_pairs: int = SUPERSET_PAIRS,
         gpu: str = "L4", tag: str = "", overwrite: bool = False):
    fn = extract if gpu == "L4" else extract.with_options(gpu=gpu)
    meta = json.loads(fn.remote(model, n_pairs, tag, overwrite))
    t = meta["timing_sec"]
    print("\n=== measured ===")
    print(f"model    : {meta['model']} @ {meta['model_revision'][:10]} on {meta['gpu']}")
    print(f"pairs    : {meta['pairs_per_style']}  ({meta['n_examples']} examples)")
    print(f"forward  : {t['forward']}s ({t['sec_per_example']} s/example); wall {t['total']}s")
    print(f"sample   : {meta['sample_fingerprint']}  truncation {meta['truncation']}")
    print(f"next     : modal volume get rh-cache {meta['slug']} cache/ && "
          f"python analysis/check_parity.py {meta['slug']}")
