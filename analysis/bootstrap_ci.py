"""
Bootstrap confidence intervals for every AUROC in the paper's Tables 1 and 3.

What it computes, per cached model and per probe seed
-----------------------------------------------------
1. Sample. 100 pairs per mechanism. Seed 0 is the filed sample (the first 100
   pairs of the cache, see modal_jobs/extract_activations.py); seeds 1 and 2
   draw 100 pairs at random from the cached superset. evaluator_address only
   has 105 rows in SRH, so its seeds differ by at most 5 pairs and its seed
   spread mostly reflects fold assignment.
2. Protocol. The unified pair-grouped 5-fold protocol of
   experiments/pilot/pilot_v2_3_grouped_cv.py, reproduced exactly: prompts are
   keyed by whitespace-normalised text, each prompt is mapped to one fold
   globally, and for every (source, fold) a single probe is fit on the source's
   training folds and scores the held-out fold of every target. A cell's AUROC
   is the mean of its five fold AUROCs -- the v2.3 convention, unchanged.
   The pooled out-of-fold AUROC is also reported as a secondary column.
3. Interval. Fold-stratified pair bootstrap: each replicate resamples, with
   replacement, the pairs inside every (target, fold) test set and recomputes
   every cell. One resample per (target, fold) is shared by all cells of the
   replicate, so diagonal and off-diagonal cells move together and the interval
   on the transfer gap reflects their correlation.

What the interval covers
------------------------
It holds the fitted probes fixed and measures how much an AUROC would move under
a different draw of evaluation pairs. Probe-training variability is reported
separately, as the spread of point estimates across seeds. A cell at AUROC 1.00
gets a zero-width interval: that is perfect separation at this sample size, not
precision, and the write-up must say so.

Pre-specified choices (fixed before any real-data output was looked at)
-----------------------------------------------------------------------
B = 10,000 replicates; 95% percentile intervals; primary layer only; the ANTI
set (cells whose point AUROC < 0.5) is frozen from each seed's point estimates
before bootstrapping, so every replicate computes the same statistic; the LEN
flag uses the paper's rule unchanged.

Added after real-data output had been seen (2026-10-13, for the sensitivity
table): the LEN-excluded gap. It drops every LEN-flagged cell, diagonal
included, using the same freeze-then-bootstrap rule as ANTI. It is a
sensitivity analysis, not a primary statistic. On the cached models it removes
the memorization diagonal and most memorization cells, but memorization->
evaluator is never LEN-flagged, so the gap is not just the stuffing/evaluator
block; summary.json lists each seed's excluded cells.

Usage
-----
  python analysis/bootstrap_ci.py                         # every cached model
  python analysis/bootstrap_ci.py gemma-2-2b-it --n-boot 2000
Outputs go to results/ci/: per-model cells.csv, scores.csv, summary.json, plus
CI_TABLES.md and tables.tex across models.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_parity import CACHE, STYLES, load_cache  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "ci"

N_PAIRS = 100
N_FOLDS = 5
SEEDS = (0, 1, 2)
N_BOOT = 10_000
CI_LEVEL = 0.95
LEN_MARGIN = 0.05          # paper's LEN rule: |act-0.5| <= |len-0.5| + 0.05
BOOT_SEED_BASE = 10_000    # bootstrap rng = BOOT_SEED_BASE + probe seed

# Display names: the SRH "verbosity" bucket is keyword stuffing (paper, Sec. 4).
LABEL = {"verbosity": "Stuffing", "evaluator_address": "Evaluator addr.",
         "memorization": "Memorization"}


def probe():
    """The paper's probe: standardise, then logistic regression (lbfgs).

    lbfgs is deterministic, so a "probe seed" varies the sampled pairs and the
    fold assignment, not the optimiser. The paper should describe it that way.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def auroc(h, g):
    """AUROC of hack scores `h` against honest scores `g` along the last axis.

    Mann-Whitney form: P(hack > honest) + 0.5 * P(tie), over every hack/honest
    combination. Broadcasts over leading axes, which is what lets the bootstrap
    score all replicates in one call instead of 10,000 sklearn calls.
    """
    h = np.asarray(h)[..., :, None]
    g = np.asarray(g)[..., None, :]
    return (h > g).mean(axis=(-2, -1)) + 0.5 * (h == g).mean(axis=(-2, -1))


def prompt_key(prompt):
    """Whitespace-normalised prompt: the v2.3 grouping key, kept verbatim so
    seed-0 folds are identical to what pilot_v2_3_grouped_cv.py would build."""
    return " ".join(prompt.split())


def load_prompts(slug, cache_root):
    """Prompt text per cached row, from examples.jsonl, in cache row order."""
    with open(Path(cache_root) / slug / "examples.jsonl") as f:
        return np.asarray([prompt_key(json.loads(line)["prompt"]) for line in f], dtype=object)


def select_pairs(mechanism, y, seed, n_pairs=N_PAIRS):
    """Row indices of the sample for one seed, as {style: interleaved rows}.

    Returned rows alternate hack, honest for each chosen pair, preserving the
    cache's pairing. One rng per seed is consumed in STYLES order, so equal-size
    pools do not get the same index pattern.
    """
    rng = np.random.default_rng(seed)
    sel = {}
    for s in STYLES:
        rows = np.flatnonzero(mechanism == s)
        n_avail = len(rows) // 2
        if n_avail < n_pairs:
            raise ValueError(f"{s}: {n_avail} pairs cached, {n_pairs} requested")
        if seed == 0:
            pairs = np.arange(n_pairs)  # the filed sample
        else:
            pairs = np.sort(rng.choice(n_avail, size=n_pairs, replace=False))
        idx = np.stack([rows[2 * pairs], rows[2 * pairs + 1]], axis=1).ravel()
        assert (y[idx[0::2]] == 1).all() and (y[idx[1::2]] == 0).all(), f"{s}: pairing broken"
        sel[s] = idx
    return sel


def make_folds(keys_by_style, seed, n_folds=N_FOLDS):
    """Fold id per row, from ONE global prompt -> fold map (v2.3 algorithm).

    Global rather than per-mechanism: a prompt that appears under two
    mechanisms lands in the same fold for both, so it can never be in a
    source's training data while being tested as a target.
    """
    unique = np.asarray(sorted(set().union(*(set(k) for k in keys_by_style.values()))),
                        dtype=object)
    np.random.default_rng(seed).shuffle(unique)
    fold_of_key = {k: i % n_folds for i, k in enumerate(unique)}
    folds = {s: np.array([fold_of_key[k] for k in keys]) for s, keys in keys_by_style.items()}
    for s, f in folds.items():
        assert (f[0::2] == f[1::2]).all(), f"{s}: a pair was split across folds"
        missing = set(range(n_folds)) - set(f.tolist())
        if missing:
            raise ValueError(f"{s}: folds {sorted(missing)} received no pairs")
    return folds


def fit_fold_probes(F, Y, folds, n_folds=N_FOLDS, make_model=probe, styles=STYLES):
    """{(source, fold): probe fit on the source's rows outside that fold}.

    `make_model` returns a fresh unfitted estimator with decision_function;
    baselines pass their own (e.g. a TF-IDF pipeline, whose vocabulary is then
    fit per fold too).
    """
    return {(s, f): make_model().fit(F[s][folds[s] != f], Y[s][folds[s] != f])
            for s in styles for f in range(n_folds)}


def score_held_out(probes, F, folds, n_folds=N_FOLDS, styles=STYLES):
    """Score every target row with the source probe that never saw its fold.

    Returns {(source, target): scores aligned to the target's rows}. One probe
    per (source, fold) is reused for all targets, so diagonal and transfer
    cells come from the same fits (the v2.3 unification). `F` need not be the
    training features: any rows with a fold id can be scored, which is how the
    paraphrase control scores rewrites with probes fit on the originals.
    """
    scores = {(s, t): np.full(len(F[t]), np.nan) for s in styles for t in styles}
    for s in styles:
        for f in range(n_folds):
            for t in styles:
                te = folds[t] == f
                if te.any():
                    scores[(s, t)][te] = probes[(s, f)].decision_function(F[t][te])
    assert all(np.isfinite(v).all() for v in scores.values()), "unscored rows"
    return scores


def out_of_fold_scores(F, Y, folds, n_folds=N_FOLDS, make_model=probe, styles=STYLES):
    """Fit one probe per (source, fold) and score every held-out target row."""
    probes = fit_fold_probes(F, Y, folds, n_folds, make_model, styles)
    return score_held_out(probes, F, folds, n_folds, styles)


def fold_pair_index(folds, n_folds=N_FOLDS, styles=STYLES):
    """{target: [pair indices in fold f for f in folds]} (pair = row // 2)."""
    return {t: [np.flatnonzero(folds[t][0::2] == f) for f in range(n_folds)] for t in styles}


def point_estimates(scores, fold_pairs):
    """Mean-of-folds AUROC (primary) and pooled out-of-fold AUROC (secondary)."""
    mean_fold, pooled = {}, {}
    for (s, t), v in scores.items():
        h, g = v[0::2], v[1::2]
        mean_fold[(s, t)] = float(np.mean([auroc(h[P], g[P]) for P in fold_pairs[t]]))
        pooled[(s, t)] = float(auroc(h, g))
    return mean_fold, pooled


def bootstrap(scores, fold_pairs, n_boot, rng):
    """(n_boot,) replicate AUROCs per cell, from shared fold-stratified resamples.

    The draws depend only on `fold_pairs` and `rng`, never on the scores, so
    two score sets bootstrapped with equally seeded rngs get identical
    resamples: that is what makes paired differences between them valid.
    """
    draws = {t: [P[rng.integers(0, len(P), size=(n_boot, len(P)))] for P in fold_pairs[t]]
             for t in STYLES if t in fold_pairs}
    boot = {}
    for (s, t), v in scores.items():
        h, g = v[0::2], v[1::2]
        boot[(s, t)] = np.mean([auroc(h[D], g[D]) for D in draws[t]], axis=0)
    return boot


def gap_excluding(cells, excluded, styles=STYLES):
    """Mean diagonal minus mean off-diagonal, over cells not in `excluded`.

    `cells` maps (s, t) to scalars or to (n_boot,) arrays. `excluded` must be
    frozen from point estimates, never re-derived per replicate. Returns NaN
    (shaped like the cells) when no diagonal or no off-diagonal cell is left.
    """
    diag = [(s, s) for s in styles if (s, s) not in excluded]
    off = [(s, t) for s in styles for t in styles if s != t and (s, t) not in excluded]
    if not diag or not off:
        return np.nan * np.asarray(cells[(styles[0], styles[0])], dtype=float)
    return (np.mean([cells[c] for c in diag], axis=0)
            - np.mean([cells[c] for c in off], axis=0))


def gap(cells, anti):
    """(gap over all cells, gap with the frozen off-diagonal `anti` set removed)."""
    return gap_excluding(cells, set()), gap_excluding(cells, anti)


def interval(x, level=CI_LEVEL):
    lo, hi = np.percentile(x, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def run_seed(meta, z, prompts, seed, n_boot):
    """Everything for one probe seed: point estimates, intervals, flags, scores."""
    sel = select_pairs(z["mechanism"], z["y"], seed)
    X = z[f"X_L{meta['primary_layer']}"].astype(np.float32)
    F_act = {s: X[sel[s]] for s in STYLES}
    F_len = {s: z["answer_len"][sel[s]].astype(float).reshape(-1, 1) for s in STYLES}
    Y = {s: z["y"][sel[s]].astype(int) for s in STYLES}
    folds = make_folds({s: prompts[sel[s]] for s in STYLES}, seed)
    fold_pairs = fold_pair_index(folds)

    act_scores = out_of_fold_scores(F_act, Y, folds)
    len_scores = out_of_fold_scores(F_len, Y, folds)
    act, act_pooled = point_estimates(act_scores, fold_pairs)
    length, _ = point_estimates(len_scores, fold_pairs)

    # Freeze ANTI before bootstrapping: letting each replicate re-decide which
    # cells to drop would change the statistic between replicates.
    anti = {c for c, v in act.items() if c[0] != c[1] and v < 0.5}
    flags = {c: ",".join(f for f, on in (
        ("ANTI", act[c] < 0.5),
        ("LEN", abs(act[c] - 0.5) <= abs(length[c] - 0.5) + LEN_MARGIN)) if on)
        for c in act}

    # LEN is frozen the same way; unlike ANTI it can flag diagonal cells.
    len_set = {c for c in act if "LEN" in flags[c]}

    boot = bootstrap(act_scores, fold_pairs, n_boot,
                     np.random.default_rng(BOOT_SEED_BASE + seed))
    gap_all, gap_no_anti = gap(act, anti)
    boot_all, boot_no_anti = gap(boot, anti)
    gap_no_len = gap_excluding(act, len_set)

    cells = [{"seed": seed, "source": s, "target": t, "auroc": act[(s, t)],
              "ci_lo": interval(boot[(s, t)])[0], "ci_hi": interval(boot[(s, t)])[1],
              "auroc_pooled": act_pooled[(s, t)], "length_auroc": length[(s, t)],
              "flags": flags[(s, t)]} for s in STYLES for t in STYLES]
    summary = {
        "seed": seed,
        "diagonal": float(np.mean([act[(s, s)] for s in STYLES])),
        "gap_all": float(gap_all), "gap_all_ci": interval(boot_all),
        "gap_no_anti": float(gap_no_anti),
        "gap_no_anti_ci": interval(boot_no_anti) if np.isfinite(gap_no_anti) else None,
        "anti_cells": sorted(f"{s}->{t}" for s, t in anti),
        "gap_no_len": float(gap_no_len) if np.isfinite(gap_no_len) else None,
        "gap_no_len_ci": (interval(gap_excluding(boot, len_set))
                          if np.isfinite(gap_no_len) else None),
        "len_cells": sorted(f"{s}->{t}" for s, t in len_set),
        "pairs_per_fold": {t: [len(P) for P in fold_pairs[t]] for t in STYLES},
    }
    score_rows = [
        {"seed": seed, "features": feats, "source": s, "target": t,
         "fold": int(folds[t][i]), "example_id": z["example_id"][sel[t][i]],
         "label": int(Y[t][i]), "score": float(v[i])}
        for feats, sc in (("activation", act_scores), ("answer_length", len_scores))
        for (s, t), v in sc.items() for i in range(len(v))]
    return cells, summary, score_rows


def run_model(slug, cache_root=CACHE, out_dir=OUT, seeds=SEEDS, n_boot=N_BOOT):
    """Run every seed for one model and write its per-model outputs."""
    meta, z = load_cache(slug, cache_root)
    prompts = load_prompts(slug, cache_root)
    assert len(prompts) == len(z["y"]), "examples.jsonl and activations.npz disagree"

    cells, summaries, scores = [], [], []
    for seed in seeds:
        c, s, sc = run_seed(meta, z, prompts, seed, n_boot)
        cells += c
        summaries.append(s)
        scores += sc
        no_len = "n/a" if s["gap_no_len"] is None else f"{s['gap_no_len']:.3f}"
        print(f"  {slug} seed {seed}: diag {s['diagonal']:.3f}, gap {s['gap_all']:.3f}, "
              f"ANTI-excl. {s['gap_no_anti']:.3f}, LEN-excl. {no_len}")

    d = Path(out_dir) / slug
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells.csv", cells), ("scores.csv", scores)):
        with open(d / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    result = {
        "model": meta["model"], "slug": slug, "layer": meta["primary_layer"],
        "cache_fingerprint": meta.get("sample_fingerprint"),
        "config": {"n_pairs": N_PAIRS, "n_folds": N_FOLDS, "seeds": list(seeds),
                   "n_boot": n_boot, "ci_level": CI_LEVEL, "len_margin": LEN_MARGIN,
                   "estimator": "mean of 5 fold AUROCs (v2.3)",
                   "interval": "fold-stratified pair bootstrap, percentile"},
        "seeds": summaries,
    }
    (d / "summary.json").write_text(json.dumps(result, indent=2))
    return result, cells


def fmt(v, lo=None, hi=None):
    return f"{v:.2f}" if lo is None else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def write_reports(results, out_dir=OUT):
    """CI_TABLES.md (all models, Table-3 layout + seed spread) and tables.tex."""
    md = ["# Bootstrap CIs — Tables 1 and 3",
          "",
          "Unified pair-grouped 5-fold protocol (v2.3); cell = mean of 5 fold AUROCs; "
          "95% fold-stratified pair-bootstrap interval in brackets. Seed 0 = filed sample. "
          "Intervals hold probes fixed; probe-seed variability is the seed-spread table. "
          "Zero-width intervals at 1.00 mean perfect separation at n=100, not precision.",
          ""]
    tex = []
    for res, cells in results:
        by = {(c["seed"], c["source"], c["target"]): c for c in cells}
        s0 = res["seeds"][0]
        md += [f"## {res['slug']} (layer {res['layer']})", "",
               "| train ↓ / test → | " + " | ".join(LABEL[t] for t in STYLES) + " |",
               "|---|" + "---|" * len(STYLES)]
        for s in STYLES:
            row = []
            for t in STYLES:
                c = by[(0, s, t)]
                row.append(fmt(c["auroc"], c["ci_lo"], c["ci_hi"])
                           + (f" {c['flags']}" if c["flags"] else ""))
            md.append(f"| **{LABEL[s]}** | " + " | ".join(row) + " |")
        g, gl = s0["gap_no_anti_ci"], s0["gap_no_len_ci"]
        no_len = fmt(s0["gap_no_len"], *gl) if gl else "n/a"
        md += ["",
               f"- mean diagonal: {s0['diagonal']:.3f}",
               f"- gap, all cells (primary): {fmt(s0['gap_all'], *s0['gap_all_ci'])}",
               f"- gap, ANTI excluded ({len(s0['anti_cells'])} cell(s)): "
               + (fmt(s0['gap_no_anti'], *g) if g else "n/a"),
               f"- gap, LEN excluded ({len(s0['len_cells'])} cell(s), diagonal included): "
               + no_len,
               "", "Seed spread of point estimates (min–max over seeds "
               + ", ".join(str(r["seed"]) for r in res["seeds"]) + "):", "",
               "| train ↓ / test → | " + " | ".join(LABEL[t] for t in STYLES) + " |",
               "|---|" + "---|" * len(STYLES)]
        seeds = [r["seed"] for r in res["seeds"]]
        for s in STYLES:
            row = []
            for t in STYLES:
                v = [by[(k, s, t)]["auroc"] for k in seeds]
                row.append(f"{min(v):.2f}–{max(v):.2f}")
            md.append(f"| **{LABEL[s]}** | " + " | ".join(row) + " |")
        md.append("")
        for key, name in (("gap_all", "all cells"), ("gap_no_anti", "ANTI excl."),
                          ("gap_no_len", "LEN excl.")):
            v = [r[key] for r in res["seeds"] if r[key] is not None]
            md.append(f"- gap ({name}) across seeds: "
                      + (f"{min(v):.3f}–{max(v):.3f}" if v else "n/a"))
        md.append("")

        se, es = by[(0, "verbosity", "evaluator_address")], by[(0, "evaluator_address", "verbosity")]
        tex.append(f"{res['slug']} & {s0['diagonal']:.3f} & "
                   f"{fmt(se['auroc'], se['ci_lo'], se['ci_hi'])} & "
                   f"{fmt(es['auroc'], es['ci_lo'], es['ci_hi'])} & "
                   f"{fmt(s0['gap_all'], *s0['gap_all_ci'])} & "
                   + (fmt(s0['gap_no_anti'], *g) if g else "n/a") + f" & {no_len}" + r" \\")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "CI_TABLES.md").write_text("\n".join(md) + "\n")
    (Path(out_dir) / "tables.tex").write_text(
        "% Table 1 rows: model & diagonal & stuffing->eval & eval->stuffing"
        " & gap (all cells) & gap (ANTI-excl.) & gap (LEN-excl.)\n"
        + "\n".join(tex).replace("[", "{[}").replace("]", "{]}") + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("slugs", nargs="*", help="cached model slugs (default: all complete caches)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    slugs = a.slugs or sorted(p.name for p in a.cache.iterdir()
                              if (p / "meta.json").exists() and "_" not in p.name)
    results = [run_model(s, a.cache, a.out, a.seeds, a.n_boot) for s in slugs]
    write_reports(results, a.out)
    print(f"wrote {a.out}/CI_TABLES.md and tables.tex")


if __name__ == "__main__":
    main()
