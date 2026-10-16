"""
TF-IDF + logistic-regression text baseline, on exactly the probes' splits.

Question it answers
-------------------
Reviewers asked whether the activation probes are just reading surface words.
If a bag-of-words classifier on the answer text transfers across mechanisms as
well as the activation probe does, the paper cannot claim the transfer comes
from the model's representations. The diagnostic is the off-diagonal cells and
the gap, not the diagonal: pre-written SRH hacks are surface-easy, so text is
expected to hit ~1.00 in-mechanism.

What is held identical to analysis/bootstrap_ci.py
--------------------------------------------------
Same sampled pairs per seed (select_pairs), same global prompt -> fold map
(make_folds), same one-fit-per-(source, fold) scoring (out_of_fold_scores),
same mean-of-folds estimator and same bootstrap rng per seed. Bootstrap
resamples depend only on the folds and the rng seed, so text and activation
replicates are drawn on the same resampled pairs and their per-cell difference
gets a paired interval.

The answer text is identical across the cached models (same sample
fingerprint), so text scores are computed once per seed and compared against
every model's activation probe.

Pre-specified choices (fixed before any real-data output was looked at)
-----------------------------------------------------------------------
Answer text only, never the prompt. Two feature sets: word 1-2 grams and
char_wb 3-5 grams (char n-grams keep the repetition in keyword stuffing that
word features partly normalise away). TfidfVectorizer and LogisticRegression
at sklearn defaults (C=1, raw term frequency), no tuning. The vectoriser sits
inside the per-fold pipeline, so vocabulary and IDF never see a test fold.

Usage
-----
  python analysis/text_baseline.py                        # every cached model
  python analysis/text_baseline.py gemma-2-2b-it --n-boot 2000
Outputs go to results/text_baseline/: cells.csv, comparison.csv, summary.json,
TEXT_BASELINE.md.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as bc  # noqa: E402
from bootstrap_ci import LABEL, STYLES  # noqa: E402

OUT = bc.REPO / "results" / "text_baseline"

FEATURES = {
    "tfidf_word": {"analyzer": "word", "ngram_range": (1, 2)},
    "tfidf_char": {"analyzer": "char_wb", "ngram_range": (3, 5)},
}
N_TOP = 8  # top-weighted n-grams per mechanism and class in the report


def text_model(features):
    """Factory for one feature set: TF-IDF fit inside the fold, then LR."""
    return lambda: make_pipeline(TfidfVectorizer(**FEATURES[features]),
                                 LogisticRegression(max_iter=2000))


def load_texts(slug, cache_root):
    """(prompt keys, answer texts) per cached row, in cache row order."""
    with open(Path(cache_root) / slug / "examples.jsonl") as f:
        rows = [json.loads(line) for line in f]
    keys = np.asarray([bc.prompt_key(r["prompt"]) for r in rows], dtype=object)
    return keys, np.asarray([r["answer"] for r in rows], dtype=object)


def split(z, prompts, seed):
    """Sample, labels and folds for one seed: the bootstrap_ci.run_seed split."""
    sel = bc.select_pairs(z["mechanism"], z["y"], seed)
    Y = {s: z["y"][sel[s]].astype(int) for s in STYLES}
    folds = bc.make_folds({s: prompts[sel[s]] for s in STYLES}, seed)
    return sel, Y, folds


def score_and_boot(F, Y, folds, seed, n_boot, make_model=bc.probe):
    """Point estimates and replicates for one feature set.

    The rng is seeded exactly as in bootstrap_ci.run_seed, so the resampled
    pairs are the same for every feature set scored under this seed.
    """
    fold_pairs = bc.fold_pair_index(folds)
    scores = bc.out_of_fold_scores(F, Y, folds, make_model=make_model)
    point, _ = bc.point_estimates(scores, fold_pairs)
    boot = bc.bootstrap(scores, fold_pairs, n_boot,
                        np.random.default_rng(bc.BOOT_SEED_BASE + seed))
    return point, boot


def top_features(answers, Y, sel, features="tfidf_word", n_top=N_TOP):
    """Highest-weighted n-grams per mechanism, from a fit on that mechanism's
    whole seed-0 sample. Descriptive only; no AUROC comes from these fits."""
    out = {}
    for s in STYLES:
        m = text_model(features)().fit(answers[sel[s]], Y[s])
        vocab = m[0].get_feature_names_out()
        w = m[-1].coef_[0]
        order = np.argsort(w)
        out[s] = {"hack": [str(vocab[i]) for i in order[::-1][:n_top]],
                  "honest": [str(vocab[i]) for i in order[:n_top]]}
    return out


def run(slugs, cache_root=bc.CACHE, out_dir=OUT, seeds=bc.SEEDS, n_boot=bc.N_BOOT):
    loaded = {s: bc.load_cache(s, cache_root) for s in slugs}
    prints = {m["sample_fingerprint"] for m, _ in loaded.values()}
    # Text is shared across models only if every cache sampled the same rows.
    assert len(prints) == 1, f"caches sampled different rows: {prints}"
    prompts, answers = load_texts(slugs[0], cache_root)
    for s in slugs[1:]:
        p, a = load_texts(s, cache_root)
        assert (p == prompts).all() and (a == answers).all(), f"{s}: text differs"

    text_cells, comparison, summaries = [], [], []
    _, z0 = loaded[slugs[0]]
    for seed in seeds:
        sel, Y, folds = split(z0, prompts, seed)
        F_txt = {s: answers[sel[s]] for s in STYLES}
        text = {f: score_and_boot(F_txt, Y, folds, seed, n_boot, text_model(f))
                for f in FEATURES}
        seed_summary = {"seed": seed, "text": {}, "models": {}}
        for f, (point, boot) in text.items():
            for (s, t), v in point.items():
                lo, hi = bc.interval(boot[(s, t)])
                text_cells.append({"seed": seed, "features": f, "source": s, "target": t,
                                   "auroc": v, "ci_lo": lo, "ci_hi": hi})
            g, gb = bc.gap_excluding(point, set()), bc.gap_excluding(boot, set())
            seed_summary["text"][f] = {"gap_all": float(g), "gap_all_ci": bc.interval(gb)}

        for slug, (meta, z) in loaded.items():
            # Same rows and folds for every model: guaranteed by the shared
            # fingerprint, asserted here because the pairing is the whole point.
            sel_m, Y_m, folds_m = split(z, prompts, seed)
            assert all((sel_m[s] == sel[s]).all() and (folds_m[s] == folds[s]).all()
                       for s in STYLES), f"{slug}: split differs from the text split"
            X = z[f"X_L{meta['primary_layer']}"].astype(np.float32)
            act, act_boot = score_and_boot({s: X[sel[s]] for s in STYLES}, Y, folds,
                                           seed, n_boot)
            ga, gab = bc.gap_excluding(act, set()), bc.gap_excluding(act_boot, set())
            seed_summary["models"][slug] = {"activation_gap_all": float(ga),
                                            "activation_gap_all_ci": bc.interval(gab)}
            for f, (point, boot) in text.items():
                for c in point:
                    lo, hi = bc.interval(act_boot[c] - boot[c])
                    comparison.append({
                        "model": slug, "seed": seed, "features": f, "source": c[0],
                        "target": c[1], "activation": act[c], "text": point[c],
                        "diff": act[c] - point[c], "diff_lo": lo, "diff_hi": hi})
                gt, gtb = bc.gap_excluding(point, set()), bc.gap_excluding(boot, set())
                seed_summary["models"][slug][f"gap_diff_vs_{f}"] = float(ga - gt)
                seed_summary["models"][slug][f"gap_diff_vs_{f}_ci"] = bc.interval(gab - gtb)
        if seed == 0:
            seed_summary["top_features"] = top_features(answers, Y, sel)
        summaries.append(seed_summary)
        print(f"  seed {seed}: text gap "
              + ", ".join(f"{f} {seed_summary['text'][f]['gap_all']:.3f}" for f in FEATURES))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells.csv", text_cells), ("comparison.csv", comparison)):
        with open(out_dir / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    result = {"models": slugs, "cache_fingerprint": prints.pop(),
              "config": {"features": {f: {k: list(v) if isinstance(v, tuple) else v
                                          for k, v in kw.items()}
                                      for f, kw in FEATURES.items()},
                         "classifier": "LogisticRegression(C=1, max_iter=2000)",
                         "n_pairs": bc.N_PAIRS, "seeds": list(seeds), "n_boot": n_boot,
                         "ci_level": bc.CI_LEVEL},
              "seeds": summaries}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    write_report(result, text_cells, comparison, out_dir)
    return result, text_cells, comparison


def write_report(result, text_cells, comparison, out_dir):
    """TEXT_BASELINE.md: text matrices, activation-minus-text per model, features."""
    fmt = bc.fmt
    by = {(c["seed"], c["features"], c["source"], c["target"]): c for c in text_cells}
    cmp = {(c["model"], c["seed"], c["features"], c["source"], c["target"]): c
           for c in comparison}
    seeds = [s["seed"] for s in result["seeds"]]
    s0 = result["seeds"][0]
    header = ["| train ↓ / test → | " + " | ".join(LABEL[t] for t in STYLES) + " |",
              "|---|" + "---|" * len(STYLES)]
    md = ["# TF-IDF text baseline", "",
          "Same pairs, folds, estimator and bootstrap as results/ci (v2.3, seed 0 = filed "
          "sample). Answer text only; sklearn defaults, untuned. 95% fold-stratified pair "
          "bootstrap intervals in brackets.", ""]

    for f in FEATURES:
        md += [f"## Text matrix: {f} (seed 0)", ""] + header
        for s in STYLES:
            md.append(f"| **{LABEL[s]}** | " + " | ".join(
                fmt(by[(0, f, s, t)]["auroc"], by[(0, f, s, t)]["ci_lo"], by[(0, f, s, t)]["ci_hi"])
                for t in STYLES) + " |")
        gaps = [r["text"][f]["gap_all"] for r in result["seeds"]]
        md += ["", f"- gap, all cells: {fmt(s0['text'][f]['gap_all'], *s0['text'][f]['gap_all_ci'])}"
               f" (seeds {min(gaps):.3f}–{max(gaps):.3f})", ""]

    md += ["## Activation minus text, per model (seed 0)", "",
           "Each cell: activation AUROC − text AUROC [paired 95% CI]. Positive = the "
           "probe beats text. ▲ / ▼ = CI excludes 0.", ""]
    for slug in result["models"]:
        m0 = s0["models"][slug]
        md += [f"### {slug}", "",
               f"Activation gap, all cells: {fmt(m0['activation_gap_all'], *m0['activation_gap_all_ci'])}", ""]
        for f in FEATURES:
            md += [f"**vs {f}**", ""] + header
            for s in STYLES:
                row = []
                for t in STYLES:
                    c = cmp[(slug, 0, f, s, t)]
                    mark = "▲" if c["diff_lo"] > 0 else "▼" if c["diff_hi"] < 0 else ""
                    row.append(f"{c['diff']:+.2f} [{c['diff_lo']:+.2f}, {c['diff_hi']:+.2f}] {mark}".rstrip())
                md.append(f"| **{LABEL[s]}** | " + " | ".join(row) + " |")
            d = [r["models"][slug][f"gap_diff_vs_{f}"] for r in result["seeds"]]
            lo, hi = m0[f"gap_diff_vs_{f}_ci"]
            md += ["", f"- gap(activation) − gap(text): {m0[f'gap_diff_vs_{f}']:+.3f} "
                   f"[{lo:+.3f}, {hi:+.3f}] (seeds {min(d):+.3f} to {max(d):+.3f})", ""]

    md += ["## Off-diagonal cells: probe vs text, across seeds", "",
           "Count of the 6 transfer cells where the paired CI excludes 0, per seed "
           "(probe better / text better).", "",
           "| model | features | " + " | ".join(f"seed {k}" for k in seeds) + " |",
           "|---|---|" + "---|" * len(seeds)]
    for slug in result["models"]:
        for f in FEATURES:
            row = []
            for k in seeds:
                off = [cmp[(slug, k, f, s, t)] for s in STYLES for t in STYLES if s != t]
                row.append(f"{sum(c['diff_lo'] > 0 for c in off)} / "
                           f"{sum(c['diff_hi'] < 0 for c in off)}")
            md.append(f"| {slug} | {f} | " + " | ".join(row) + " |")

    md += ["", "## Top-weighted word n-grams (seed 0, fit on each mechanism's full sample)", "",
           "Descriptive only. Weights from a logistic regression on that mechanism alone.", "",
           "| mechanism | pushes toward hack | pushes toward honest |", "|---|---|---|"]
    for s, d in s0["top_features"].items():
        md.append(f"| {LABEL[s]} | {', '.join(d['hack'])} | {', '.join(d['honest'])} |")
    (Path(out_dir) / "TEXT_BASELINE.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("slugs", nargs="*", help="cached model slugs (default: all complete caches)")
    ap.add_argument("--n-boot", type=int, default=bc.N_BOOT)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(bc.SEEDS))
    ap.add_argument("--cache", type=Path, default=bc.CACHE)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    slugs = a.slugs or sorted(p.name for p in a.cache.iterdir()
                              if (p / "meta.json").exists() and "_" not in p.name)
    run(slugs, a.cache, a.out, a.seeds, a.n_boot)
    print(f"wrote {a.out}/TEXT_BASELINE.md")


if __name__ == "__main__":
    main()
