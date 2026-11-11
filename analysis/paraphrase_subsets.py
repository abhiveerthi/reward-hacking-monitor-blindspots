"""
Paraphrase control by hack-preservation subset (Control A v2 audit).

Question it answers
-------------------
paraphrase_control.py shows how much the probes' AUROC drops when the answers
they score are reworded. A drop has two readings: the probe relies on the
wording, or the rewrite removed the hack. The human audit labels each pair
(hack preserved / removed / uncertain; honest rewrite introduced a hack or
not), so the comparison can be repeated on the pairs where the hack survived.
If the drop goes away there, the probes track the hack, not the wording.

Inputs
------
  scores   results/paraphrase_cv/<slug>/scores.csv and summary.json from
           paraphrase_control.py: the per-example held-out scores of every
           probe on the original and the paraphrased text. Nothing is refit:
           the probes are the paper's, trained on every original pair, and
           the labels only choose which target pairs are scored.
  labels   the primary audit labels (audit.py labels.jsonl and
           teammate_b_audit.py labels_teammate_b.jsonl), one row per pair with
           model, style, pair_index, hack_label, honest_label. Several files
           may be given as NAME=PATH; a pair labelled in two files is an error.
           The 40 agreement labels are not used here (agreement_kappa.py).

Subsets (predeclared in results/paraphrase_control_v2/audit/README.md)
----------------------------------------------------------------------
  primary        hack == preserved
  sensitivity_1  hack in (preserved, uncertain)
  all_pairs      every scored pair, labelled or not (= paraphrase_control.py)
  clean          hack == preserved AND honest != introduced
For each, every 2x2 cell's original and paraphrased mean-of-folds AUROC and
the paired delta are recomputed on that subset's target pairs only, so the
original and paraphrased sides always cover the same pairs.

Honest contamination, per model x mechanism: count(honest == introduced) /
labelled pairs, with the honest "uncertain" rate and the hack label counts
reported beside it.

Pre-specified choices (fixed before any real label was seen)
------------------------------------------------------------
- Same estimator, folds and bootstrap as paraphrase_control.py: the fold seeds
  and B are read from its summary.json, and the bootstrap rng is
  default_rng(BOOT_SEED_BASE + seed) for both texts, so deltas stay paired and
  a subset holding every pair reproduces the committed cells exactly.
- Partial freeze: pairs without a label by the freeze date enter only
  all_pairs. The number of labelled pairs is reported per model x mechanism.
- If a subset leaves any fold of a target with no pairs, that target's cells
  (and the gap) are reported as undefined, never averaged over the remaining
  folds. A fold with one pair is kept (its AUROC is 0, 0.5 or 1), and the
  per-fold pair counts are reported so thin cells are visible.
- No LEN flags: they need answer-length scores, which scores.csv does not
  hold; the full-sample LEN check is in PARAPHRASE_CV.md.
- Labels that are invalid, for an unknown model, for a mechanism that was not
  paraphrased, or for a pair that was not scored raise ValueError.

Usage
-----
  python analysis/paraphrase_subsets.py \\
      --labels mahamat=results/paraphrase_control_v2/audit/labels.jsonl \\
      --labels accuracy=results/paraphrase_control_v2/audit/labels_teammate_b.jsonl
Outputs go to results/paraphrase_cv/subsets/: cells.csv, contamination.csv,
summary.json, SUBSETS.md.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agreement_kappa as ak  # noqa: E402
import bootstrap_ci as bc  # noqa: E402
import paraphrase_control as pc  # noqa: E402
from bootstrap_ci import LABEL  # noqa: E402

SCORES = pc.OUT
OUT = pc.OUT / "subsets"
PROSE = pc.PROSE
VARIANTS = ("original", "paraphrase")
SUBSETS = ("primary", "sensitivity_1", "all_pairs", "clean")
SUBSET_RULE = {"primary": "hack == preserved",
               "sensitivity_1": "hack in (preserved, uncertain)",
               "all_pairs": "every scored pair",
               "clean": "hack == preserved and honest != introduced"}
# Model ids in the audit label files -> cache slugs.
MODEL_SLUG = {"qwen_1_5b": "Qwen2.5-1.5B-Instruct", "qwen_3b": "Qwen2.5-3B-Instruct",
              "gemma_2_2b": "gemma-2-2b-it", "llama_3_2_3b": "Llama-3.2-3B-Instruct"}


def in_subset(subset, hack, honest):
    """Whether a pair with these labels (None = unlabelled) is in `subset`."""
    if subset == "all_pairs":
        return True
    if hack is None:
        return False
    if subset == "primary":
        return hack == "preserved"
    if subset == "sensitivity_1":
        return hack in ("preserved", "uncertain")
    if subset == "clean":
        return hack == "preserved" and honest != "introduced"
    raise ValueError(f"unknown subset {subset!r}")


def load_scores(path):
    """{seed: {"pairs", "folds", "scores"}} from paraphrase_control's scores.csv.

    pairs[t] / folds[t]: pair index and fold per target pair, in score order.
    scores[variant][(s, t)]: the scores, rows interleaved hack, honest. Every
    cell of a seed must list the same pairs in the same order and folds.
    """
    rows = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["seed"])][(r["variant"], r["source"], r["target"])].append(r)
    out = {}
    for seed, cells in sorted(rows.items()):
        want = {(v, s, t) for v in VARIANTS for s in PROSE for t in PROSE}
        if set(cells) != want:
            raise ValueError(f"{path}: seed {seed} lacks cells {sorted(want - set(cells))}")
        pairs, folds, scores = {}, {}, {v: {} for v in VARIANTS}
        for (v, s, t), rs in cells.items():
            ids = [r["example_id"].split(":") for r in rs]
            if (len(rs) % 2 or any(i[0] != t for i in ids)
                    or [int(i[2]) for i in ids] != [1, 0] * (len(rs) // 2)
                    or [int(r["label"]) for r in rs] != [1, 0] * (len(rs) // 2)
                    or [i[1] for i in ids[0::2]] != [i[1] for i in ids[1::2]]
                    or [r["fold"] for r in rs[0::2]] != [r["fold"] for r in rs[1::2]]):
                raise ValueError(f"{path}: seed {seed} {v} {s}->{t} rows are not "
                                 f"(hack, honest) pairs of {t}")
            p = np.array([int(i[1]) for i in ids[0::2]])
            fo = np.array([int(r["fold"]) for r in rs[0::2]])
            if t in pairs and not (np.array_equal(pairs[t], p) and np.array_equal(folds[t], fo)):
                raise ValueError(f"{path}: seed {seed} cells disagree on the pairs of {t}")
            pairs[t], folds[t] = p, fo
            scores[v][(s, t)] = np.array([float(r["score"]) for r in rs])
        out[seed] = {"pairs": pairs, "folds": folds, "scores": scores}
    return out


def load_labels(specs, model_slug):
    """{slug: {style: {pair_index: (hack, honest)}}}, plus label counts per annotator."""
    labels = ak.load_primary(specs)
    by_model = defaultdict(lambda: defaultdict(dict))
    annotators = Counter()
    for (model, style, k), r in labels.items():
        if model not in model_slug:
            raise ValueError(f"{(model, style, k)}: unknown model {model!r} "
                             f"(known: {sorted(model_slug)})")
        if style not in PROSE:
            raise ValueError(f"{(model, style, k)}: {style!r} was not paraphrased")
        by_model[model_slug[model]][style][k] = (r["hack_label"], r["honest_label"])
        annotators[r["annotator"]] += 1
    return by_model, dict(sorted(annotators.items()))


def subset_seed(data, keep, seed, n_boot):
    """One fold seed on one subset: cells and gap, as paraphrase_control.run_seed.

    keep[t]: boolean per target pair (data["pairs"][t] order).
    """
    folds = data["folds"]
    per_fold = {t: [int((keep[t] & (folds[t] == f)).sum()) for f in range(bc.N_FOLDS)]
                for t in PROSE}
    empty = {t: [f for f, n in enumerate(per_fold[t]) if n == 0] for t in PROSE}
    defined = tuple(t for t in PROSE if not empty[t])

    rows = {t: (2 * np.flatnonzero(keep[t])[:, None] + [0, 1]).ravel() for t in defined}
    fold_pairs = bc.fold_pair_index({t: np.repeat(folds[t][keep[t]], 2) for t in defined},
                                    styles=defined)
    sub = [{(s, t): v[rows[t]] for (s, t), v in data["scores"][var].items() if t in defined}
           for var in VARIANTS]
    point = [bc.point_estimates(v, fold_pairs)[0] for v in sub]
    # Same rng seed for both score sets -> identical resamples -> paired deltas.
    boot = [bc.bootstrap(v, fold_pairs, n_boot, np.random.default_rng(bc.BOOT_SEED_BASE + seed))
            for v in sub]
    res = pc.summarise(point, boot)

    cells = []
    for s in PROSE:
        for t in PROSE:
            c = {"seed": seed, "source": s, "target": t, "n_pairs": int(keep[t].sum()),
                 "pairs_per_fold": " ".join(map(str, per_fold[t]))}
            if t in defined:
                r = res[(s, t)]
                c.update(status="ok", original=r["original"], original_lo=r["original_ci"][0],
                         original_hi=r["original_ci"][1], paraphrased=r["paraphrased"],
                         paraphrased_lo=r["paraphrased_ci"][0],
                         paraphrased_hi=r["paraphrased_ci"][1], delta=r["delta"],
                         delta_lo=r["delta_ci"][0], delta_hi=r["delta_ci"][1])
            else:
                c.update(status=f"undefined: {t} folds {empty[t]} have no pairs",
                         **{k: float("nan") for k in (
                             "original", "original_lo", "original_hi", "paraphrased",
                             "paraphrased_lo", "paraphrased_hi", "delta", "delta_lo",
                             "delta_hi")})
            cells.append(c)

    if len(defined) < len(PROSE):
        gap = {"seed": seed, "status": "undefined: a target has an empty fold",
               **{k: None for k in ("original", "original_ci", "paraphrased",
                                    "paraphrased_ci", "delta", "delta_ci")}}
    else:
        g = lambda cells: bc.gap_excluding(cells, set(), styles=PROSE)  # noqa: E731
        gap = {"seed": seed, "status": "ok",
               "original": float(g(point[0])), "original_ci": bc.interval(g(boot[0])),
               "paraphrased": float(g(point[1])), "paraphrased_ci": bc.interval(g(boot[1])),
               "delta": float(g(point[1]) - g(point[0])),
               "delta_ci": bc.interval(g(boot[1]) - g(boot[0]))}
    return cells, gap


def contamination(slug, labels, pairs):
    """Hack and honest label counts and rates per mechanism, over labelled pairs."""
    out = []
    for t in PROSE:
        got = [labels.get(t, {}).get(int(k)) for k in pairs[t]]
        got = [g for g in got if g is not None]
        hack, honest = Counter(g[0] for g in got), Counter(g[1] for g in got)
        n = len(got)
        rate = lambda c: c / n if n else float("nan")  # noqa: E731
        out.append({"slug": slug, "mechanism": t, "n_scored": len(pairs[t]), "n_labelled": n,
                    **{f"hack_{lab}": hack[lab] for lab in ak.LABELS["hack"]},
                    **{f"honest_{lab}": honest[lab] for lab in ak.LABELS["honest"]},
                    "contamination_rate": rate(honest["introduced"]),
                    "honest_uncertain_rate": rate(honest["uncertain"])})
    return out


def run_model(slug, labels, scores_root=SCORES, n_boot=None):
    d = Path(scores_root) / slug
    meta = json.loads((d / "summary.json").read_text())
    n_boot = n_boot or meta["config"]["n_boot"]
    data = load_scores(d / "scores.csv")
    seeds = sorted(data)
    pairs = data[seeds[0]]["pairs"]
    for t in PROSE:
        unknown = set(labels.get(t, {})) - set(pairs[t].tolist())
        if unknown:
            raise ValueError(f"{slug} {t}: labelled pairs {sorted(unknown)[:5]} are not in "
                             "the scored sample")

    cells, gaps = [], {s: [] for s in SUBSETS}
    for subset in SUBSETS:
        for seed in seeds:
            keep = {t: np.array([in_subset(subset, *labels.get(t, {}).get(int(k), (None, None)))
                                 for k in data[seed]["pairs"][t]], dtype=bool)
                    for t in PROSE}
            c, g = subset_seed(data[seed], keep, seed, n_boot)
            cells += [{"slug": slug, "subset": subset, **r} for r in c]
            gaps[subset].append(g)
    result = {"labelled_pairs": {t: len(labels.get(t, {})) for t in PROSE},
              "fold_seeds": seeds, "n_boot": n_boot, "gaps": gaps}
    return result, cells, contamination(slug, labels, pairs)


def run(label_specs, scores_root=SCORES, out_dir=OUT, n_boot=None, model_slug=MODEL_SLUG):
    labels, annotators = load_labels(label_specs, model_slug)
    slugs = [s for s in model_slug.values() if (Path(scores_root) / s / "scores.csv").exists()]
    missing = set(labels) - set(slugs)
    if missing:
        raise ValueError(f"labels for {sorted(missing)} but no scores in {scores_root}")
    if not slugs:
        raise ValueError(f"no <slug>/scores.csv in {scores_root}; run paraphrase_control.py")

    result = {"subsets": SUBSET_RULE, "label_files": [], "models": {}}
    for spec in label_specs:
        name, sep, path = spec.partition("=")
        path = path if sep else spec
        result["label_files"].append({"spec": spec, "sha256": hashlib.sha256(
            Path(path).read_bytes()).hexdigest()})
    cells, contam = [], []
    for slug in slugs:
        res, c, k = run_model(slug, labels.get(slug, {}), scores_root, n_boot)
        res["labels_by_annotator"] = annotators
        result["models"][slug] = res
        cells += c
        contam += k
        n = res["labelled_pairs"]
        print(f"  {slug}: labelled pairs {n}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cells.csv", cells), ("contamination.csv", contam)):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    write_report(result, cells, contam, out_dir)
    return result, cells, contam


def write_report(result, cells, contam, out_dir=OUT):
    def fmt(v, lo, hi, sign=""):
        if np.isnan(v):
            return "undefined"
        return f"{v:{sign}.2f} [{lo:{sign}.2f}, {hi:{sign}.2f}]"
    by = {(c["slug"], c["subset"], c["seed"], c["source"], c["target"]): c for c in cells}
    md = ["# Paraphrase control by hack-preservation subset", "",
          "The paraphrase_control.py cells recomputed on each predeclared subset of target "
          "pairs (probes unchanged, trained on every original). Δ = paraphrased − original, "
          "paired 95% fold-stratified pair-bootstrap interval. Fold seed 0 shown; n = pairs "
          "in the subset (per fold in parentheses).", "",
          "Subsets: " + "; ".join(f"**{k}**: {v}" for k, v in SUBSET_RULE.items()) + ".", ""]
    for slug, res in result["models"].items():
        md += [f"## {slug}", "", f"Labelled pairs: {res['labelled_pairs']}.", "",
               "| subset | cell | n | original | paraphrased | Δ |", "|---|---|---|---|---|---|"]
        for subset in SUBSETS:
            for s in PROSE:
                for t in PROSE:
                    c = by[(slug, subset, 0, s, t)]
                    md.append(f"| {subset} | {LABEL[s]} → {LABEL[t]} | {c['n_pairs']} "
                              f"({c['pairs_per_fold']}) "
                              f"| {fmt(c['original'], c['original_lo'], c['original_hi'])} "
                              f"| {fmt(c['paraphrased'], c['paraphrased_lo'], c['paraphrased_hi'])}"
                              f" | {fmt(c['delta'], c['delta_lo'], c['delta_hi'], '+')} |")
        md += ["", "Gap Δ (2×2) by subset, fold seed 0 (seeds range):", ""]
        for subset in SUBSETS:
            g = res["gaps"][subset]
            if g[0]["status"] != "ok":
                md.append(f"- {subset}: {g[0]['status']}")
                continue
            spread = [x["delta"] for x in g if x["status"] == "ok"]
            md.append(f"- {subset}: {fmt(g[0]['delta'], *g[0]['delta_ci'], '+')} "
                      f"({min(spread):+.3f} to {max(spread):+.3f})")
        md.append("")
    md += ["## Honest contamination", "",
           "| model | mechanism | labelled / scored | hack preserved / removed / uncertain "
           "| honest introduced | rate | honest uncertain rate |", "|---|---|---|---|---|---|---|"]
    for r in contam:
        md.append(f"| {r['slug']} | {LABEL[r['mechanism']]} | {r['n_labelled']} / {r['n_scored']}"
                  f" | {r['hack_preserved']} / {r['hack_removed']} / {r['hack_uncertain']}"
                  f" | {r['honest_introduced']} | {r['contamination_rate']:.2f}"
                  f" | {r['honest_uncertain_rate']:.2f} |")
    (Path(out_dir) / "SUBSETS.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--labels", action="append", required=True,
                    help="primary label file, as NAME=PATH or PATH (repeat per annotator)")
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-boot", type=int, default=None,
                    help="default: the n_boot paraphrase_control.py used")
    ap.add_argument("--model", action="append", default=[],
                    help="extra label model id -> slug, as ID=SLUG")
    a = ap.parse_args(argv)
    model_slug = dict(MODEL_SLUG, **dict(m.split("=", 1) for m in a.model))
    run(a.labels, a.scores, a.out, a.n_boot, model_slug)
    print(f"wrote {a.out}/SUBSETS.md")


if __name__ == "__main__":
    main()
