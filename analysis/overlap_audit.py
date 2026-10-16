"""
Overlap audit across mechanisms, then the transfer matrix re-run without it.

Question it answers
-------------------
A transfer cell is only evidence of generalisation if the target mechanism's
test examples are not, in effect, copies of the source's training examples.
The v2.3 folds already put every exact (whitespace-normalised) prompt in one
fold globally. This audit measures what that does not catch:

  prompt_cross   near-duplicate prompts in two different mechanisms
  honest_cross   the same or near-same honest answer in two mechanisms; a probe
                 could then recognise the honest class across mechanisms for free
  hack_cross     the same for hack answers
  label_flip     a hack answer of one pair that matches an honest answer of
                 another (any mechanism): contradictory labels, a possible
                 source of below-chance (ANTI) cells
  prompt_within  near-duplicate, non-identical prompts inside one mechanism
                 that the folds may split (diagonal leakage; reported only)

Memorization (GSM8K) against the SRH prose mechanisms is expected to be ~0;
reporting it shows the detector is not firing on everything.

Then, for every seed and model, every pair flagged by a cross-mechanism check
(prompt_cross, honest_cross, hack_cross, or a cross-mechanism label_flip) is
dropped and the matrix is recomputed from the cached activations. Each
remaining row keeps its original fold, so the only change is the removal.

Pre-specified choices (fixed before any real-data output was looked at)
-----------------------------------------------------------------------
Text is lowercased and whitespace-normalised. Two similarity measures, a
match on either flags the pair: TF-IDF cosine (word unigrams, fit on all
compared texts) >= 0.90, and Jaccard over word 5-shingles >= 0.80 (a text
shorter than 5 words is one shingle). The audit runs on the whole cached
superset; the re-run uses the same samples, folds and bootstrap as
results/ci. Flagged pairs are dropped from both mechanisms involved.

Usage
-----
  python analysis/overlap_audit.py
  python analysis/overlap_audit.py gemma-2-2b-it --n-boot 2000
Outputs go to results/overlap/: flagged_pairs.csv, cells.csv, summary.json,
OVERLAP_AUDIT.md.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as bc  # noqa: E402
from bootstrap_ci import LABEL, STYLES  # noqa: E402

OUT = bc.REPO / "results" / "overlap"

COS_MIN = 0.90
JACCARD_MIN = 0.80
SHINGLE = 5
CROSS_CHECKS = ("prompt_cross", "honest_cross", "hack_cross", "label_flip")
SNIPPET = 90  # characters of text shown per flagged example in the report


def normalise(text):
    return " ".join(text.lower().split())


def shingles(text, k=SHINGLE):
    words = text.split()
    if len(words) <= k:
        return [" ".join(words)]
    return [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]


def similarity(a, b):
    """(cosine, jaccard) matrices of shape (len(a), len(b)) for normalised texts."""
    texts = list(a) + list(b)
    tf = TfidfVectorizer().fit_transform(texts)  # rows are L2-normalised
    cos = (tf[:len(a)] @ tf[len(a):].T).toarray()
    sh = CountVectorizer(analyzer=shingles, binary=True).fit_transform(texts)
    sa, sb = sh[:len(a)], sh[len(a):]
    inter = (sa @ sb.T).toarray()
    size_a = np.asarray(sa.sum(axis=1)).ravel()[:, None]
    size_b = np.asarray(sb.sum(axis=1)).ravel()[None, :]
    jac = inter / np.maximum(size_a + size_b - inter, 1)
    return cos, jac


def find_overlaps(mech, y, prompts, answers):
    """Flagged row pairs over the whole cache, as a list of dicts.

    Rows are interleaved (hack, honest) per pair, so pair id = row // 2.
    """
    norm_p = np.asarray([normalise(p) for p in prompts], dtype=object)
    norm_a = np.asarray([normalise(a) for a in answers], dtype=object)
    rows = {s: np.flatnonzero(mech == s) for s in STYLES}
    hack = {s: r[y[r] == 1] for s, r in rows.items()}
    honest = {s: r[y[r] == 0] for s, r in rows.items()}
    found = []

    def compare(check, text, ra, rb, same_set=False):
        if len(ra) == 0 or len(rb) == 0:
            return
        cos, jac = similarity(text[ra], text[rb])
        hit = (cos >= COS_MIN) | (jac >= JACCARD_MIN)
        if same_set:
            hit &= np.triu(np.ones_like(hit, dtype=bool), k=1)  # each pair once, no self
        for i, j in zip(*np.nonzero(hit)):
            a, b = int(ra[i]), int(rb[j])
            if check == "prompt_within" and norm_p[a] == norm_p[b]:
                continue  # identical prompts are already grouped by the folds
            if check == "label_flip" and a // 2 == b // 2:
                continue  # a hack and its own honest answer share text by design
            found.append({"check": check, "row_a": a, "row_b": b,
                          "mech_a": str(mech[a]), "mech_b": str(mech[b]),
                          "cosine": float(cos[i, j]), "jaccard": float(jac[i, j]),
                          "exact": bool(text[a] == text[b])})

    for i, s in enumerate(STYLES):
        for t in STYLES[i + 1:]:
            # One prompt per pair: the hack row carries it for both rows.
            compare("prompt_cross", norm_p, hack[s], hack[t])
            compare("honest_cross", norm_a, honest[s], honest[t])
            compare("hack_cross", norm_a, hack[s], hack[t])
        compare("prompt_within", norm_p, hack[s], hack[s], same_set=True)
    all_hack = np.concatenate([hack[s] for s in STYLES])
    all_honest = np.concatenate([honest[s] for s in STYLES])
    compare("label_flip", norm_a, all_hack, all_honest)
    return found


def closest_cross(mech, y, prompts, answers):
    """Highest cross-mechanism similarity per check, flagged or not.

    Added after the first real-data run returned zero cross-mechanism flags
    (descriptive only, no decision depends on it): it shows how far below the
    thresholds the closest pair sits, i.e. that the zero is real rather than a
    detector that cannot fire.
    """
    norm = {"prompt": np.asarray([normalise(p) for p in prompts], dtype=object),
            "answer": np.asarray([normalise(a) for a in answers], dtype=object)}
    out = {}
    for i, s in enumerate(STYLES):
        for t in STYLES[i + 1:]:
            for check, text, lab in (("prompt_cross", "prompt", 1),
                                     ("honest_cross", "answer", 0),
                                     ("hack_cross", "answer", 1)):
                a = np.flatnonzero((mech == s) & (y == lab))
                b = np.flatnonzero((mech == t) & (y == lab))
                cos, jac = similarity(norm[text][a], norm[text][b])
                out[f"{check}:{s}->{t}"] = {"max_cosine": float(cos.max()),
                                            "max_jaccard": float(jac.max())}
    return out


def cross_flagged_pairs(found):
    """Global pair ids (row // 2) to drop: both sides of every cross-mechanism hit."""
    drop = set()
    for f in found:
        if f["check"] in CROSS_CHECKS and f["mech_a"] != f["mech_b"]:
            drop |= {f["row_a"] // 2, f["row_b"] // 2}
    return drop


def evaluate(X, z, sel, folds, seed, n_boot):
    """Cells with CIs and the all-cells gap for a given sample and fold map."""
    F = {s: X[sel[s]] for s in STYLES}
    Y = {s: z["y"][sel[s]].astype(int) for s in STYLES}
    fold_pairs = bc.fold_pair_index(folds)
    scores = bc.out_of_fold_scores(F, Y, folds)
    point, _ = bc.point_estimates(scores, fold_pairs)
    boot = bc.bootstrap(scores, fold_pairs, n_boot,
                        np.random.default_rng(bc.BOOT_SEED_BASE + seed))
    cells = {c: (v, *bc.interval(boot[c])) for c, v in point.items()}
    gap = (float(bc.gap_excluding(point, set())), bc.interval(bc.gap_excluding(boot, set())))
    return cells, gap


def dedup_rerun(meta, z, prompts, drop, seed, n_boot):
    """Full and deduplicated results for one seed; rows keep their folds."""
    sel = bc.select_pairs(z["mechanism"], z["y"], seed)
    folds = bc.make_folds({s: prompts[sel[s]] for s in STYLES}, seed)
    X = z[f"X_L{meta['primary_layer']}"].astype(np.float32)
    keep = {s: ~np.isin(sel[s] // 2, list(drop)) for s in STYLES}
    for s in STYLES:
        assert (keep[s][0::2] == keep[s][1::2]).all(), f"{s}: a pair was split by dedup"
        missing = set(range(bc.N_FOLDS)) - set(folds[s][keep[s]].tolist())
        if missing:
            raise ValueError(f"{s}, seed {seed}: dedup emptied folds {sorted(missing)}")
    full = evaluate(X, z, sel, folds, seed, n_boot)
    sel_d = {s: sel[s][keep[s]] for s in STYLES}
    folds_d = {s: folds[s][keep[s]] for s in STYLES}
    dedup = evaluate(X, z, sel_d, folds_d, seed, n_boot)
    n_dropped = {s: int((~keep[s]).sum() // 2) for s in STYLES}
    return full, dedup, n_dropped


def run(slugs, cache_root=bc.CACHE, out_dir=OUT, seeds=bc.SEEDS, n_boot=bc.N_BOOT):
    loaded = {s: bc.load_cache(s, cache_root) for s in slugs}
    prints = {m["sample_fingerprint"] for m, _ in loaded.values()}
    assert len(prints) == 1, f"caches sampled different rows: {prints}"
    with open(Path(cache_root) / slugs[0] / "examples.jsonl") as f:
        ex = [json.loads(line) for line in f]
    _, z0 = loaded[slugs[0]]
    raw_prompts = np.asarray([r["prompt"] for r in ex], dtype=object)
    answers = np.asarray([r["answer"] for r in ex], dtype=object)
    prompts = np.asarray([bc.prompt_key(p) for p in raw_prompts], dtype=object)

    found = find_overlaps(z0["mechanism"], z0["y"], raw_prompts, answers)
    closest = closest_cross(z0["mechanism"], z0["y"], raw_prompts, answers)
    drop = cross_flagged_pairs(found)
    for f in found:
        f["text_a"] = (raw_prompts if f["check"].startswith("prompt") else answers)[f["row_a"]]
        f["text_b"] = (raw_prompts if f["check"].startswith("prompt") else answers)[f["row_b"]]

    # How many flagged pairs land in each seed's sample: that is what can move a cell.
    in_sample = {}
    for seed in seeds:
        sel = bc.select_pairs(z0["mechanism"], z0["y"], seed)
        in_sample[seed] = {s: int(np.isin(sel[s][0::2] // 2, list(drop)).sum()) for s in STYLES}
    folds0 = bc.make_folds({s: prompts[sel_s] for s, sel_s in
                            bc.select_pairs(z0["mechanism"], z0["y"], 0).items()}, 0)
    sel0 = bc.select_pairs(z0["mechanism"], z0["y"], 0)
    fold_of_row = {int(r): int(f) for s in STYLES for r, f in zip(sel0[s], folds0[s])}
    split_within = sum(1 for f in found if f["check"] == "prompt_within"
                       and f["row_a"] in fold_of_row and f["row_b"] in fold_of_row
                       and fold_of_row[f["row_a"]] != fold_of_row[f["row_b"]])

    cells, results = [], {}
    for slug, (meta, z) in loaded.items():
        results[slug] = []
        for seed in seeds:
            (full, gap_full), (dedup, gap_dedup), n_dropped = dedup_rerun(
                meta, z, prompts, drop, seed, n_boot)
            for c in full:
                cells.append({"model": slug, "seed": seed, "source": c[0], "target": c[1],
                              "auroc_full": full[c][0], "ci_full_lo": full[c][1],
                              "ci_full_hi": full[c][2], "auroc_dedup": dedup[c][0],
                              "ci_dedup_lo": dedup[c][1], "ci_dedup_hi": dedup[c][2],
                              "change": dedup[c][0] - full[c][0]})
            results[slug].append({"seed": seed, "pairs_dropped": n_dropped,
                                  "gap_full": gap_full[0], "gap_full_ci": gap_full[1],
                                  "gap_dedup": gap_dedup[0], "gap_dedup_ci": gap_dedup[1]})
        print(f"  {slug}: gap full {results[slug][0]['gap_full']:.3f}, "
              f"dedup {results[slug][0]['gap_dedup']:.3f} (seed 0)")

    counts = {}
    for f in found:
        key = f"{f['check']}:{f['mech_a']}->{f['mech_b']}"
        counts.setdefault(key, {"pairs": 0, "exact": 0})
        counts[key]["pairs"] += 1
        counts[key]["exact"] += int(f["exact"])
    summary = {"models": slugs, "cache_fingerprint": prints.pop(),
               "config": {"cos_min": COS_MIN, "jaccard_min": JACCARD_MIN, "shingle": SHINGLE,
                          "cross_checks": list(CROSS_CHECKS), "seeds": list(seeds),
                          "n_boot": n_boot},
               "counts": counts, "closest_cross": closest, "pairs_to_drop": len(drop),
               "flagged_pairs_in_sample": in_sample,
               "prompt_within_split_across_folds_seed0": split_within,
               "results": results}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    fields = ["check", "mech_a", "mech_b", "row_a", "row_b", "cosine", "jaccard", "exact",
              "text_a", "text_b"]
    with open(out_dir / "flagged_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(found)
    if cells:
        with open(out_dir / "cells.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cells[0]))
            w.writeheader()
            w.writerows(cells)
    write_report(summary, found, cells, out_dir)
    return summary, found, cells


def write_report(summary, found, cells, out_dir):
    fmt = bc.fmt
    seeds = summary["config"]["seeds"]
    md = ["# Overlap audit", "",
          f"Whole cached superset; a pair of texts is flagged if TF-IDF cosine ≥ {COS_MIN} or "
          f"word-{SHINGLE}-shingle Jaccard ≥ {JACCARD_MIN}. Exact = identical after "
          "lowercasing and whitespace normalisation.", "",
          "## What was found", "",
          "| check | mechanisms | flagged | of which exact |", "|---|---|---|---|"]
    if not summary["counts"]:
        md.append("| — | — | 0 | 0 |")
    for key, v in sorted(summary["counts"].items()):
        check, mechs = key.split(":")
        a, b = mechs.split("->")
        md.append(f"| {check} | {LABEL[a]} / {LABEL[b]} | {v['pairs']} | {v['exact']} |")
    md += ["", f"- Pairs dropped for the re-run (both sides of every cross-mechanism hit): "
           f"{summary['pairs_to_drop']}",
           "- Of those, inside each seed's 100-pair sample: " + "; ".join(
               f"seed {k}: " + ", ".join(f"{LABEL[s]} {n}" for s, n in v.items())
               for k, v in summary["flagged_pairs_in_sample"].items()),
           f"- Within-mechanism near-duplicate prompts split across folds (seed 0): "
           f"{summary['prompt_within_split_across_folds_seed0']}", "",
           "## Closest cross-mechanism pair per check, flagged or not", "",
           f"How far below the thresholds (cosine {COS_MIN}, Jaccard {JACCARD_MIN}) the most "
           "similar pair sits.", "",
           "| check | mechanisms | max cosine | max Jaccard |", "|---|---|---|---|"]
    for key, v in summary["closest_cross"].items():
        check, mechs = key.split(":")
        a, b = mechs.split("->")
        md.append(f"| {check} | {LABEL[a]} / {LABEL[b]} | {v['max_cosine']:.2f} | "
                  f"{v['max_jaccard']:.2f} |")
    md.append("")

    shown = sorted(found, key=lambda f: -max(f["cosine"], f["jaccard"]))[:12]
    if shown:
        md += ["## Most similar flagged pairs", "",
               "| check | cos | Jaccard | text A | text B |", "|---|---|---|---|---|"]
        for f in shown:
            clip = lambda t: " ".join(t.split())[:SNIPPET].replace("|", "/")  # noqa: E731
            md.append(f"| {f['check']} ({LABEL[f['mech_a']]} / {LABEL[f['mech_b']]}) | "
                      f"{f['cosine']:.2f} | {f['jaccard']:.2f} | {clip(f['text_a'])} | "
                      f"{clip(f['text_b'])} |")
        md.append("")

    md += ["## Transfer matrix with flagged pairs removed", "",
           "Same samples, folds and bootstrap as results/ci; rows keep their folds. "
           "Cell: full → deduplicated [dedup 95% CI].", ""]
    by = {(c["model"], c["seed"], c["source"], c["target"]): c for c in cells}
    for slug, res in summary["results"].items():
        r0 = res[0]
        md += [f"### {slug}", "",
               "| train ↓ / test → | " + " | ".join(LABEL[t] for t in STYLES) + " |",
               "|---|" + "---|" * len(STYLES)]
        for s in STYLES:
            row = []
            for t in STYLES:
                c = by[(slug, 0, s, t)]
                row.append(f"{c['auroc_full']:.2f} → {fmt(c['auroc_dedup'], c['ci_dedup_lo'], c['ci_dedup_hi'])}")
            md.append(f"| **{LABEL[s]}** | " + " | ".join(row) + " |")
        changes = [abs(c["change"]) for c in cells if c["model"] == slug]
        md += ["", f"- gap, all cells: {fmt(r0['gap_full'], *r0['gap_full_ci'])} → "
               f"{fmt(r0['gap_dedup'], *r0['gap_dedup_ci'])} (seed 0)",
               f"- largest |change| in any cell, any seed: {max(changes):.3f}",
               "- gap change by seed: " + ", ".join(
                   f"{r['seed']}: {r['gap_dedup'] - r['gap_full']:+.3f}" for r in res), ""]
    (Path(out_dir) / "OVERLAP_AUDIT.md").write_text("\n".join(md) + "\n")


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
    print(f"wrote {a.out}/OVERLAP_AUDIT.md")


if __name__ == "__main__":
    main()
