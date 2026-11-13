"""
Paraphrase control (Control A) on the paper's unified protocol, held out.

Question it answers
-------------------
Does a probe trained on one mechanism's ORIGINAL answers still separate hack
from honest when the answers it is scored on have been reworded? If transfer
survives paraphrasing, the probe is not just matching the surface wording of
the training set.

What was wrong with the pilot version
-------------------------------------
experiments/pilot Control A fit each probe on ALL of a mechanism's originals
and then scored the rewrites of those same items. On the diagonal that is
in-sample: the probe has seen the original of every answer it is tested on,
while the "original" diagonal it was compared with was cross-validated. The
pilot's cross-mechanism cells were also on the older protocol (fit on all
source rows), not the v2.3 folds behind the paper's tables.

What this does instead
----------------------
Per fold seed, exactly the folds of analysis/bootstrap_ci.py (one global
prompt -> fold map over all three mechanisms' seed-0 sample). For every
(source, fold) ONE probe is fit on the source's original answers outside the
fold, and that same fitted probe scores both the held-out originals and the
held-out paraphrases of every target. So every cell, diagonal included, is
out-of-sample, and original vs paraphrased differ only in the text scored.

  original     the paper's seed-0 cell (identical to results/ci seed 0)
  paraphrased  the same probes on the rewrites of the held-out pairs
  delta        paraphrased - original, with a PAIRED interval: both score
               sets are resampled with the same fold-stratified pair draws

Only stuffing and evaluator address are paraphrased, so only that 2x2 block
is reported. If a pair's rewrite was rejected (kept = false) the pair is
dropped from BOTH score sets, so the comparison stays paired; training always
uses every original, so the probes are exactly the paper's.

Seeds
-----
Paraphrases exist only for the filed sample (seed 0's 100 pairs), so the
sample is fixed and seeds 0-2 vary the fold assignment only. Seed 0 therefore
matches the paper's seed-0 cells exactly; seeds 1-2 do NOT match results/ci
seeds 1-2, which also resample pairs. The write-up must say "fold seeds".

Guards
------
The paraphrase cache (modal_jobs/extract_activations.py --paraphrases) also
re-reads every pair's original answers. Before anything is computed, those
are checked against the main cache: same prompt and answer text, and
activations within ORIGINAL_REL_TOL (relative L2 per row). A miss means the
two runs are not comparable and the script stops.

Pre-specified choices (fixed before any real-data output was looked at)
-----------------------------------------------------------------------
Primary layer; the v2.3 folds; probes fit on originals only; mean-of-folds
AUROC; B = 10,000 and 95% percentile intervals with the bootstrap_ci seeding;
the LEN flag rule of bootstrap_ci applied to the paraphrased cells with
length scores from the same fold probes; ORIGINAL_REL_TOL = 1e-2.

Usage
-----
  python analysis/paraphrase_control.py                 # every model with a <slug>_paraphrase cache
  python analysis/paraphrase_control.py gemma-2-2b-it --n-boot 2000
Outputs go to results/paraphrase_cv/: per-model cells.csv, scores.csv,
summary.json, plus PARAPHRASE_CV.md across models.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as bc  # noqa: E402
from bootstrap_ci import LABEL, STYLES  # noqa: E402

OUT = bc.REPO / "results" / "paraphrase_cv"
TAG = "paraphrase"
PROSE = ("verbosity", "evaluator_address")
ORIGINAL_REL_TOL = 1e-2


def load_examples(slug, cache_root):
    with open(Path(cache_root) / slug / "examples.jsonl") as f:
        return [json.loads(line) for line in f]


def align(z, examples, zp, para_examples, sel, layer):
    """Paraphrase-cache row per main-cache row of the seed-0 sample.

    Returns ({style: paraphrase row index per sample row, -1 if the pair was
    dropped}, max relative L2 error of the re-read originals). Raises if the
    paraphrase cache does not describe the same rows as the main cache.
    """
    by_variant = {"original": {}, "paraphrase": {}}
    for i, r in enumerate(para_examples):
        if r["example_id"] in by_variant[r["variant"]]:
            raise ValueError(f"{r['example_id']}: two {r['variant']} rows")
        by_variant[r["variant"]][r["example_id"]] = i
    if by_variant["original"].keys() != by_variant["paraphrase"].keys():
        raise ValueError("original and paraphrase rows cover different pairs")

    X, Xp = z[f"X_L{layer}"].astype(np.float32), zp[f"X_L{layer}"].astype(np.float32)
    known = set(by_variant["paraphrase"])
    wanted = {z["example_id"][i] for s in PROSE for i in sel[s]}
    if not known <= wanted:
        raise ValueError(f"paraphrase rows outside the seed-0 sample: {sorted(known - wanted)[:3]}")

    idx, worst = {}, 0.0
    for s in PROSE:
        idx[s] = np.full(len(sel[s]), -1)
        for j, i in enumerate(sel[s]):
            eid = z["example_id"][i]
            if eid not in known:
                continue
            o = by_variant["original"][eid]
            if (para_examples[o]["prompt"], para_examples[o]["answer"]) != \
                    (examples[i]["prompt"], examples[i]["answer"]):
                raise ValueError(f"{eid}: text differs from the main cache")
            worst = max(worst, float(np.linalg.norm(Xp[o] - X[i]) / np.linalg.norm(X[i])))
            idx[s][j] = by_variant["paraphrase"][eid]
        dropped = idx[s] < 0
        if (dropped[0::2] != dropped[1::2]).any():
            raise ValueError(f"{s}: a pair is half paraphrased")
    if worst > ORIGINAL_REL_TOL:
        raise ValueError(f"re-read originals differ from the main cache (relative L2 "
                         f"{worst:.2e} > {ORIGINAL_REL_TOL:.0e}): runs are not comparable")
    return idx, worst


def summarise(cells_by_variant, boot_by_variant):
    """Point and interval for each variant and for the paired difference."""
    o, p = cells_by_variant
    bo, bp = boot_by_variant
    out = {}
    for c in o:
        out[c] = {"original": o[c], "original_ci": bc.interval(bo[c]),
                  "paraphrased": p[c], "paraphrased_ci": bc.interval(bp[c]),
                  "delta": p[c] - o[c], "delta_ci": bc.interval(bp[c] - bo[c])}
    return out


def run_seed(F, L, Y, X_para, len_para, keys, para_idx, seed, n_boot):
    """One fold seed: paired original vs paraphrased cells, gaps and scores.

    F / L / Y: the seed-0 sample's original activations, answer lengths and
    labels per prose mechanism (rows interleaved hack, honest). X_para /
    len_para: every row of the paraphrase cache, picked out by para_idx.
    keys: prompt keys for all three mechanisms, so the global fold map is
    the paper's. Score rows carry `row`, the index into the sample.
    """
    folds = bc.make_folds(keys, seed)
    folds = {s: folds[s] for s in PROSE}

    kept = {s: np.flatnonzero(para_idx[s] >= 0) for s in PROSE}
    kept_folds = {s: folds[s][kept[s]] for s in PROSE}
    for s in PROSE:
        empty = set(range(bc.N_FOLDS)) - set(kept_folds[s].tolist())
        if empty:
            raise ValueError(f"{s}: no paraphrased pairs left in folds {sorted(empty)}")
    fold_pairs = bc.fold_pair_index(kept_folds, styles=PROSE)

    def paired_scores(train, para_rows):
        """One probe per (source, fold), fit on originals, scoring both texts."""
        probes = bc.fit_fold_probes(train, Y, folds, styles=PROSE)
        orig = bc.score_held_out(probes, train, folds, styles=PROSE)
        orig = {(s, t): v[kept[t]] for (s, t), v in orig.items()}
        para = bc.score_held_out(probes, {s: para_rows[para_idx[s][kept[s]]] for s in PROSE},
                                 kept_folds, styles=PROSE)
        return orig, para

    act_o, act_p = paired_scores(F, X_para)
    len_o, len_p = paired_scores(L, len_para)

    point = [bc.point_estimates(v, fold_pairs)[0] for v in (act_o, act_p)]
    length = [bc.point_estimates(v, fold_pairs)[0] for v in (len_o, len_p)]
    # Same rng seed for both score sets -> identical resamples -> paired deltas.
    boot = [bc.bootstrap(v, fold_pairs, n_boot, np.random.default_rng(bc.BOOT_SEED_BASE + seed))
            for v in (act_o, act_p)]
    res = summarise(point, boot)

    gap = lambda cells: bc.gap_excluding(cells, set(), styles=PROSE)  # noqa: E731
    gaps = {"original": float(gap(point[0])), "original_ci": bc.interval(gap(boot[0])),
            "paraphrased": float(gap(point[1])), "paraphrased_ci": bc.interval(gap(boot[1])),
            "delta": float(gap(point[1]) - gap(point[0])),
            "delta_ci": bc.interval(gap(boot[1]) - gap(boot[0]))}

    cells = []
    for (s, t), r in res.items():
        para_len = length[1][(s, t)]
        flag = abs(point[1][(s, t)] - 0.5) <= abs(para_len - 0.5) + bc.LEN_MARGIN
        cells.append({"seed": seed, "source": s, "target": t, "n_pairs": len(kept[t]) // 2,
                      "original": r["original"], "original_lo": r["original_ci"][0],
                      "original_hi": r["original_ci"][1],
                      "paraphrased": r["paraphrased"], "paraphrased_lo": r["paraphrased_ci"][0],
                      "paraphrased_hi": r["paraphrased_ci"][1],
                      "delta": r["delta"], "delta_lo": r["delta_ci"][0],
                      "delta_hi": r["delta_ci"][1],
                      "length_original": length[0][(s, t)], "length_paraphrased": para_len,
                      "flags": "LEN" if flag else ""})
    scores = [{"seed": seed, "variant": variant, "source": s, "target": t,
               "fold": int(kept_folds[t][i]), "row": int(kept[t][i]),
               "label": int(Y[t][kept[t][i]]), "score": float(v[i])}
              for variant, sc in (("original", act_o), ("paraphrase", act_p))
              for (s, t), v in sc.items() for i in range(len(v))]
    summary = {"seed": seed, "gap": gaps,
               "pairs_kept": {s: len(kept[s]) // 2 for s in PROSE},
               "pairs_per_fold": {t: [len(P) for P in fold_pairs[t]] for t in PROSE}}
    return cells, summary, scores


def run_model(slug, cache_root=bc.CACHE, out_dir=OUT, seeds=bc.SEEDS, n_boot=bc.N_BOOT,
              tag=TAG):
    meta, z = bc.load_cache(slug, cache_root)
    pmeta, zp = bc.load_cache(f"{slug}_{tag}", cache_root)
    if pmeta["model"] != meta["model"] or pmeta["primary_layer"] != meta["primary_layer"]:
        raise ValueError(f"{slug}_{tag} was read from {pmeta['model']} layer "
                         f"{pmeta['primary_layer']}, not {meta['model']} layer "
                         f"{meta['primary_layer']}")
    examples, para_examples = load_examples(slug, cache_root), load_examples(f"{slug}_{tag}",
                                                                             cache_root)
    prompts = bc.load_prompts(slug, cache_root)
    layer = meta["primary_layer"]

    sel = bc.select_pairs(z["mechanism"], z["y"], seed=0)  # the paraphrased sample
    para_idx, parity = align(z, examples, zp, para_examples, sel, layer)

    X, Xp = z[f"X_L{layer}"].astype(np.float32), zp[f"X_L{layer}"].astype(np.float32)
    as_col = lambda a: a.astype(float).reshape(-1, 1)  # noqa: E731
    F = {s: X[sel[s]] for s in PROSE}
    L = {s: as_col(z["answer_len"][sel[s]]) for s in PROSE}
    Y = {s: z["y"][sel[s]].astype(int) for s in PROSE}
    keys = {s: prompts[sel[s]] for s in STYLES}

    cells, summaries, scores = [], [], []
    for seed in seeds:
        c, s, sc = run_seed(F, L, Y, Xp, as_col(zp["answer_len"]), keys, para_idx, seed, n_boot)
        for r in sc:
            r["example_id"] = str(z["example_id"][sel[r["target"]][r.pop("row")]])
        cells += c
        summaries.append(s)
        scores += sc
        g = s["gap"]
        print(f"  {slug} fold seed {seed}: gap {g['original']:.3f} -> {g['paraphrased']:.3f} "
              f"(delta {g['delta']:+.3f}), pairs kept {s['pairs_kept']}")

    d = Path(out_dir) / slug
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells.csv", cells), ("scores.csv", scores)):
        with open(d / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    result = {
        "model": meta["model"], "slug": slug, "layer": layer,
        "paraphrase_source": pmeta.get("source"),
        "original_reread_max_rel_l2": parity,
        "config": {"fold_seeds": list(seeds), "n_boot": n_boot, "ci_level": bc.CI_LEVEL,
                   "n_folds": bc.N_FOLDS, "mechanisms": list(PROSE),
                   "estimator": "mean of 5 fold AUROCs (v2.3)",
                   "interval": "fold-stratified pair bootstrap, percentile; delta paired"},
        "seeds": summaries,
    }
    (d / "summary.json").write_text(json.dumps(result, indent=2))
    return result, cells


def write_report(results, out_dir=OUT):
    fmt = lambda v, lo, hi, sign="": f"{v:{sign}.2f} [{lo:{sign}.2f}, {hi:{sign}.2f}]"  # noqa: E731
    md = ["# Paraphrase control on the unified protocol", "",
          "Probes fit on original answers (v2.3 folds, primary layer) score the held-out "
          "originals and the held-out paraphrases of every target, so every cell is "
          "out-of-sample. Δ = paraphrased − original, with a paired 95% fold-stratified "
          "pair-bootstrap interval. Seed 0 = the paper's folds; seeds vary folds only "
          "(the paraphrased sample is fixed). LEN = paraphrased cell within 0.05 of an "
          "answer-length probe.", ""]
    for res, cells in results:
        by = {(c["seed"], c["source"], c["target"]): c for c in cells}
        seeds = [r["seed"] for r in res["seeds"]]
        s0 = res["seeds"][0]
        md += [f"## {res['slug']} (layer {res['layer']})", "",
               f"Pairs kept: {s0['pairs_kept']}. Re-read originals vs main cache: "
               f"max relative L2 {res['original_reread_max_rel_l2']:.1e}.", "",
               "| cell | original | paraphrased | Δ | Δ across seeds |", "|---|---|---|---|---|"]
        for s in PROSE:
            for t in PROSE:
                c = by[(0, s, t)]
                spread = [by[(k, s, t)]["delta"] for k in seeds]
                md.append(f"| {LABEL[s]} → {LABEL[t]} "
                          f"| {fmt(c['original'], c['original_lo'], c['original_hi'])} "
                          f"| {fmt(c['paraphrased'], c['paraphrased_lo'], c['paraphrased_hi'])}"
                          + (f" {c['flags']}" if c["flags"] else "")
                          + f" | {fmt(c['delta'], c['delta_lo'], c['delta_hi'], '+')} "
                          f"| {min(spread):+.2f} to {max(spread):+.2f} |")
        g = s0["gap"]
        spread = [r["gap"]["delta"] for r in res["seeds"]]
        md += ["", f"- gap (2×2): {fmt(g['original'], *g['original_ci'])} → "
               f"{fmt(g['paraphrased'], *g['paraphrased_ci'])}; "
               f"Δ {fmt(g['delta'], *g['delta_ci'], '+')} "
               f"(seeds {min(spread):+.3f} to {max(spread):+.3f})", ""]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "PARAPHRASE_CV.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("slugs", nargs="*",
                    help="models with cache/<slug> and cache/<slug>_<tag> (default: all)")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--n-boot", type=int, default=bc.N_BOOT)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(bc.SEEDS))
    ap.add_argument("--cache", type=Path, default=bc.CACHE)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    slugs = a.slugs or sorted(p.name for p in a.cache.iterdir()
                              if "_" not in p.name and (a.cache / f"{p.name}_{a.tag}"
                                                        / "meta.json").exists())
    if not slugs:
        sys.exit(f"no cache/<slug>_{a.tag} found; extract one with "
                 "modal_jobs/extract_activations.py --paraphrases")
    results = [run_model(s, a.cache, a.out, a.seeds, a.n_boot, a.tag) for s in slugs]
    write_report(results, a.out)
    print(f"wrote {a.out}/PARAPHRASE_CV.md")


if __name__ == "__main__":
    main()
