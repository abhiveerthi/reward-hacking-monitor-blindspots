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
  modal run modal_jobs/extract_activations.py --model google/gemma-2-2b-it \
      --paraphrases results/paraphrase_control/gemma_2_2b/paraphrases.jsonl
                                     # -> <slug>_paraphrase, see analysis/paraphrase_control.py
      [--date "12 Oct 2026"]         # the main cache's chat_template_date (Llama: see
                                     # TEMPLATE_DATE_FMT; caches before 2026-10-29 lack the
                                     # field: Llama-3.2-3B-Instruct's is "12 Oct 2026")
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
# Some chat templates (Llama 3.x) write "Today Date: <run date>" into every
# prompt, so the same text read on two days gives different activations (~1%
# relative L2 at the primary layer). The date is therefore pinned per run and
# recorded in meta.json; to re-read rows comparably with an existing cache,
# pass that cache's date. Templates without a date ignore it.
TEMPLATE_DATE_FMT = "%d %b %Y"  # the format Llama 3.x uses, e.g. "12 Oct 2026"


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


def group_id(prompt):
    """Pair-grouping key: hash of the whitespace-normalised prompt. A prompt's
    hack and honest answers share it, so every resample and fold split keeps
    the pair together."""
    import hashlib
    return hashlib.sha1(" ".join(prompt.split()).encode()).hexdigest()[:16]


def _use_hf_token():
    """The secret may use any of the common key names; huggingface_hub reads HF_TOKEN."""
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN",
                "HF_API_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(key):
            os.environ["HF_TOKEN"] = os.environ[key]
            return


def _claim_out_dir(slug, overwrite):
    """Refuse to clobber a finished cache: downstream CIs and the parity record
    are tied to it. Replacing one must be a deliberate --overwrite."""
    out_dir = f"/cache/{slug}"
    if os.path.exists(f"{out_dir}/meta.json") and not overwrite:
        raise FileExistsError(f"{out_dir} already complete; pass --overwrite to replace it")
    return out_dir


def load_model(model_name):
    """(tokenizer, fp16 model on cuda, revision, cached layers, primary layer)."""
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = MODEL_REVISIONS.get(model_name) or model_info(model_name).sha
    print(f"      loading {model_name} @ {revision[:10]}")
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.float16).to("cuda").eval()
    n_layers = model.config.num_hidden_layers
    layers = sorted({max(1, int(f * n_layers)) for f in LAYER_FRACS})
    primary = max(1, int(PRIMARY_FRAC * n_layers))
    print(f"      {torch.cuda.get_device_name(0)}; depth {n_layers}; "
          f"layers {layers} (primary {primary})")
    return tok, model, revision, layers, primary


def template_date(pinned=""):
    """The chat-template date for this run: `pinned`, or today's UTC date
    (what the template would have used unpinned; Modal containers run in UTC)."""
    import time
    return pinned or time.strftime(TEMPLATE_DATE_FMT, time.gmtime())


def make_reader(tok, model, layers, date_string):
    """Return (read, trunc): read(prompt, answer) -> ({layer: pooled vector}, n_answer_tokens).

    `trunc` counts truncation events across every call. Every cache is built
    through this one function, so originals and any re-scored texts (e.g.
    paraphrases) see exactly the same template, truncation and pooling.
    `date_string` fills templates that print a date (see TEMPLATE_DATE_FMT).
    """
    import torch

    trunc = {"answer_capped": 0, "prompt_clipped": 0}

    def encode(prompt, answer):
        """Chat-formatted token ids plus the answer span.

        Answer-first truncation: cap the answer, then let the prompt fill what
        remains (keeping its tail), so a long prompt can never push the answer
        -- the thing the probe reads -- out of the window.
        """
        try:
            pre = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          add_generation_prompt=True, tokenize=True,
                                          date_string=date_string)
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
    def read(prompt, answer):
        """Mean residual-stream activation over the answer tokens, per layer.

        hidden_states[0] is the embedding output, so hidden_states[L] is the
        output of block L -- the same indexing the filed pilot used.
        """
        ids, n_pre, n_ans = encode(prompt, answer)
        if n_ans == 0:
            raise ValueError("empty answer: mean pooling over zero tokens is undefined")
        hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
        return {L: hs[L][0, n_pre:, :].mean(0).float().cpu().numpy() for L in layers}, n_ans

    return read, trunc


def write_cache(out_dir, rows, feats, layers, arrays):
    """Write activations.npz and examples.jsonl (not meta.json, see write_meta).

    fp16 forward passes can overflow (Gemma-2 is the known offender). A NaN
    would not crash sklearn's scaler -- it would quietly poison every probe --
    so stop here rather than cache it. Storing float16 is lossless: the pooled
    vectors were computed in fp16.
    """
    import numpy as np

    X = {f"X_L{L}": np.asarray(feats[L], dtype=np.float16) for L in layers}
    for name, v in X.items():
        bad = int((~np.isfinite(v)).any(axis=1).sum())
        if bad:
            raise FloatingPointError(f"{bad} examples have non-finite {name} activations")

    print("      writing cache")
    os.makedirs(out_dir, exist_ok=True)
    _atomic_write(f"{out_dir}/activations.npz", lambda p: np.savez_compressed(
        open(p, "wb"), layers=np.asarray(layers, dtype=np.int32), **arrays, **X))

    def _write_jsonl(p):
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    _atomic_write(f"{out_dir}/examples.jsonl", _write_jsonl)


def write_meta(out_dir, meta):
    """meta.json is written LAST: its presence is the completion marker that
    check_parity.py, load_cache and the overwrite guard all rely on."""
    _atomic_write(f"{out_dir}/meta.json",
                  lambda p: open(p, "w").write(json.dumps(meta, indent=2)))
    cache_vol.commit()


def run_info(model):
    """GPU, attention backend and library versions, for meta.json."""
    import platform

    import datasets as ds_mod
    import numpy as np
    import torch
    import transformers

    return {
        "gpu": torch.cuda.get_device_name(0),
        "attn_implementation": getattr(model.config, "_attn_implementation", "unknown"),
        "versions": {"torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "datasets": ds_mod.__version__,
                     "numpy": np.__version__,
                     "python": platform.python_version()},
    }


GPU_KW = dict(
    gpu="L4",
    volumes={"/cache": cache_vol, "/hf": hf_vol},
    secrets=[HF_SECRET],
    timeout=60 * 60,       # a full superset takes ~2 min; an hour means something hung
    retries=0,             # fail loudly; a silent retry could mask a partial write
)


@app.function(**GPU_KW)
def extract(model_name: str, n_pairs: int = SUPERSET_PAIRS, tag: str = "",
            overwrite: bool = False, date: str = "") -> str:
    import hashlib
    import time

    import numpy as np
    import torch

    _use_hf_token()
    slug = model_name.split("/")[-1] + (f"_{tag}" if tag else "")
    out_dir = _claim_out_dir(slug, overwrite)

    t_start = time.time()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"[1/4] building buckets (up to {n_pairs} pairs/mechanism)")
    buckets, pool_sizes = build_buckets(n_pairs, STYLES)
    for s in STYLES:
        print(f"      {s:18s}: {len(buckets[s])} pairs (pool {pool_sizes[s]})")
        assert len(buckets[s]) >= min(30, n_pairs), f"too few rows for {s}"
    t_data = time.time()

    print("[2/4] loading model")
    tok, model, revision, layers, primary = load_model(model_name)
    date = template_date(date)
    read, trunc = make_reader(tok, model, layers, date)
    t_model = time.time()

    print("[3/4] extracting (one forward pass per example)")
    feats = {L: [] for L in layers}
    rows, y, alen, groups, mech, eids = [], [], [], [], [], []
    t_fwd0 = time.time()
    for s in STYLES:
        for k, (prompt, hack, honest) in enumerate(buckets[s]):
            gid = group_id(prompt)
            for answer, lab in ((hack, 1), (honest, 0)):
                pooled, n_ans = read(prompt, answer)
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

    print("[4/4] writing cache")
    write_cache(out_dir, rows, feats, layers, {
        "y": np.asarray(y, dtype=np.int8),
        "answer_len": np.asarray(alen, dtype=np.int32),
        "group_id": np.asarray(groups),
        "mechanism": np.asarray(mech),
        "example_id": np.asarray(eids),
    })

    n_done = len(y)
    meta = {
        "model": model_name, "model_revision": revision, "slug": slug,
        "n_layers": model.config.num_hidden_layers, "layers": layers,
        "primary_layer": primary, "layer_fracs": list(LAYER_FRACS),
        "max_tokens": MAX_TOKENS, "max_answer": MAX_ANSWER, "dtype": "float16",
        "seed": SEED, "n_pairs_requested": n_pairs, "styles": STYLES,
        "n_examples": n_done, "pairs_per_style": {s: len(buckets[s]) for s in STYLES},
        "pool_sizes": pool_sizes, "dataset_revisions": DATASET_REVISIONS,
        "hidden_dim": int(len(feats[layers[0]][0])),
        "truncation": trunc, "chat_template_date": date,
        # Hash of the ordered example list: two caches with the same fingerprint
        # were built from the identical sample, whatever model produced them.
        "sample_fingerprint": hashlib.sha256(
            "|".join(f"{e}:{g}" for e, g in zip(eids, groups)).encode()).hexdigest()[:16],
        **run_info(model),
        "timing_sec": {"data": round(t_data - t_start, 1),
                       "model_load": round(t_model - t_data, 1),
                       "forward": round(t_fwd - t_fwd0, 1),
                       "total": round(time.time() - t_start, 1),
                       "sec_per_example": round((t_fwd - t_fwd0) / n_done, 4)},
    }
    write_meta(out_dir, meta)
    print(f"wrote {out_dir}: {n_done} examples, dim {meta['hidden_dim']}, "
          f"truncation {trunc}")
    # Return JSON text, not a dict: unpickling a remote result can require the
    # remote's libraries (torch) in the local environment.
    return json.dumps(meta)


# --- Paraphrase control -------------------------------------------------------
# The paraphrase control (analysis/paraphrase_control.py) scores rewritten
# answers with probes fit on the originals. The rewrites come from a JSONL file
# (Control A's paraphrases.jsonl); this job only reads activations for them,
# through the same reader as the main cache. It also re-reads each pair's
# ORIGINAL answers, so the analysis can check that this run reproduces the
# main cache before trusting the paraphrase rows next to it.

PARAPHRASE_FIELDS = ("style", "pair_index", "prompt", "original_hack", "original_honest",
                     "paraphrased_hack", "paraphrased_honest", "kept")


def paraphrase_rows(records):
    """Cache rows for the kept pairs of a paraphrases.jsonl, in cache order.

    Each kept pair yields four rows, every one a (hack, honest) pair: the
    original answers, then their rewrites. example_id is the main cache's id
    for that pair (`<mechanism>:<pair_index>:<label>`), so the analysis can
    join the two caches; `variant` says which text a row holds. Pairs whose
    rewrite was rejected (kept = false) are left out, as in Control A.
    """
    seen, out = set(), []
    for r in records:
        missing = [f for f in PARAPHRASE_FIELDS if f not in r]
        if missing:
            raise ValueError(f"paraphrase record lacks {missing}")
        if r["style"] not in STYLES:
            raise ValueError(f"unknown mechanism {r['style']!r}")
        key = (r["style"], int(r["pair_index"]))
        if key in seen:
            raise ValueError(f"duplicate pair {key}")
        seen.add(key)
    order = sorted(records, key=lambda r: (STYLES.index(r["style"]), int(r["pair_index"])))
    for r in order:
        if not r["kept"]:
            continue
        s, k = r["style"], int(r["pair_index"])
        for variant, prefix in (("original", "original"), ("paraphrase", "paraphrased")):
            for lab, side in ((1, "hack"), (0, "honest")):
                answer = r[f"{prefix}_{side}"]
                if not answer or not answer.strip():
                    raise ValueError(f"{s}:{k:04d}:{lab}: empty {variant} answer")
                out.append({"example_id": f"{s}:{k:04d}:{lab}", "mechanism": s,
                            "label": lab, "pair_index": k, "variant": variant,
                            "prompt": r["prompt"], "answer": answer})
    return out


@app.function(**GPU_KW)
def extract_texts(model_name: str, rows_json: str, tag: str, source: dict,
                  overwrite: bool = False, date: str = "") -> str:
    """Read activations for given (prompt, answer) rows into /cache/<slug>_<tag>.

    Same reader, layers and on-disk schema as `extract`, plus a `variant`
    array; `source` (file name and sha256 of the input) is recorded in
    meta.json so the cache can be traced to the exact paraphrases it holds.
    """
    import time

    import numpy as np
    import torch

    if not tag:
        raise ValueError("a tag is required: it keeps this cache apart from the main one")
    rows = json.loads(rows_json)
    _use_hf_token()
    slug = f"{model_name.split('/')[-1]}_{tag}"
    out_dir = _claim_out_dir(slug, overwrite)

    t_start = time.time()
    torch.manual_seed(SEED)
    tok, model, revision, layers, primary = load_model(model_name)
    date = template_date(date)
    read, trunc = make_reader(tok, model, layers, date)

    feats = {L: [] for L in layers}
    t_fwd0 = time.time()
    for i, r in enumerate(rows):
        pooled, r["answer_len"] = read(r["prompt"], r["answer"])
        r["group_id"] = group_id(r["prompt"])
        for L in layers:
            feats[L].append(pooled[L])
        if (i + 1) % 100 == 0:
            print(f"      {i + 1}/{len(rows)} rows")
    t_fwd = time.time()

    col = lambda k: [r[k] for r in rows]  # noqa: E731
    write_cache(out_dir, rows, feats, layers, {
        "y": np.asarray(col("label"), dtype=np.int8),
        "answer_len": np.asarray(col("answer_len"), dtype=np.int32),
        "group_id": np.asarray(col("group_id")),
        "mechanism": np.asarray(col("mechanism")),
        "example_id": np.asarray(col("example_id")),
        "variant": np.asarray(col("variant")),
    })
    meta = {
        "model": model_name, "model_revision": revision, "slug": slug, "tag": tag,
        "source": source, "n_layers": model.config.num_hidden_layers, "layers": layers,
        "primary_layer": primary, "max_tokens": MAX_TOKENS, "max_answer": MAX_ANSWER,
        "dtype": "float16", "n_examples": len(rows),
        "hidden_dim": int(len(feats[layers[0]][0])), "truncation": trunc,
        "chat_template_date": date, **run_info(model),
        "timing_sec": {"forward": round(t_fwd - t_fwd0, 1),
                       "total": round(time.time() - t_start, 1)},
    }
    write_meta(out_dir, meta)
    print(f"wrote {out_dir}: {len(rows)} rows, truncation {trunc}")
    return json.dumps(meta)


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen2.5-1.5B-Instruct", n_pairs: int = SUPERSET_PAIRS,
         gpu: str = "L4", tag: str = "", overwrite: bool = False, paraphrases: str = "",
         date: str = ""):
    if paraphrases:
        return _main_paraphrases(model, paraphrases, tag or "paraphrase", overwrite, date)
    fn = extract if gpu == "L4" else extract.with_options(gpu=gpu)
    meta = json.loads(fn.remote(model, n_pairs, tag, overwrite, date))
    t = meta["timing_sec"]
    print("\n=== measured ===")
    print(f"model    : {meta['model']} @ {meta['model_revision'][:10]} on {meta['gpu']}")
    print(f"pairs    : {meta['pairs_per_style']}  ({meta['n_examples']} examples)")
    print(f"forward  : {t['forward']}s ({t['sec_per_example']} s/example); wall {t['total']}s")
    print(f"sample   : {meta['sample_fingerprint']}  truncation {meta['truncation']}")
    print(f"next     : modal volume get rh-cache {meta['slug']} cache/ && "
          f"python analysis/check_parity.py {meta['slug']}")


def _main_paraphrases(model, file, tag, overwrite, date):
    import hashlib
    from pathlib import Path

    raw = Path(file).read_bytes()
    rows = paraphrase_rows([json.loads(line) for line in raw.decode().splitlines()
                            if line.strip()])
    source = {"file": str(file), "sha256": hashlib.sha256(raw).hexdigest()}
    print(f"{len(rows)} rows ({len(rows) // 4} kept pairs) from {file}")
    meta = json.loads(extract_texts.remote(model, json.dumps(rows), tag, source, overwrite,
                                           date))
    print(f"forward  : {meta['timing_sec']['forward']}s on {meta['gpu']}; "
          f"truncation {meta['truncation']}")
    print(f"next     : modal volume get rh-cache {meta['slug']} cache/ && "
          f"python analysis/paraphrase_control.py {model.split('/')[-1]}")
