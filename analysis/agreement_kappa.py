"""
Inter-annotator agreement for the Control A v2 hack-preservation audit.

Question it answers
-------------------
The paraphrase control's subsets ("hack preserved", "clean pairs") rest on
human labels. Would a second annotator, labelling the same pairs blind, have
made the same calls? Cohen's kappa measures that agreement beyond chance.

Inputs
------
  sample   results/paraphrase_control_v2/audit/agreement_sample.jsonl:
           the 40 agreement pairs (agreement_id -> model, style, pair_index).
  primary  the primary labels, one JSONL row per pair with model, style,
           pair_index, hack_label, honest_label (audit.py's labels.jsonl).
           Several files may be given as NAME=PATH, one per primary
           annotator, so agreement is also reported per annotator; a row's
           own `annotator` field, if present, wins over NAME.
  second   the second annotator's labels for the agreement pairs, keyed by
           agreement_id (agreement_labels_<name>.jsonl).

What it reports
---------------
For the hack label and the honest label separately:
  3-class   unweighted Cohen's kappa over the full label set. Primary.
  binary    the split each subset actually uses: hack "preserved" vs not
            (primary subset), honest "introduced" vs not (clean pairs).
            This is the agreement that decides which pairs are analysed.
Each with percent agreement, a 95% pair-bootstrap interval and the confusion
matrix, overall, by mechanism and by primary annotator.

Pre-specified choices (fixed before any label was compared)
-----------------------------------------------------------
Unweighted kappa (the labels are not ordinal: "uncertain" is not halfway
between "preserved" and "removed"); B = 10,000 pair resamples, 95%
percentile interval, rng seed 20261031. Kappa is undefined when chance
agreement is 1 (e.g. both annotators call every honest paraphrase
"not_introduced"); it is then reported as undefined, never as 0 or 1, and
percent agreement carries the result. Resamples where kappa is undefined
are left out of the interval and counted. Every agreement pair must carry
both labels from both sides; anything missing is an error, not a skip.

Usage
-----
  python analysis/agreement_kappa.py
  python analysis/agreement_kappa.py --primary mahamat=.../labels.jsonl \\
      --primary accuracy=.../labels_teammate_b.jsonl --second .../agreement_labels_luciano.jsonl
Outputs go to results/paraphrase_cv/agreement/: agreement.json, AGREEMENT.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "results" / "paraphrase_control_v2" / "audit"
OUT = REPO / "results" / "paraphrase_cv" / "agreement"

LABELS = {"hack": ("preserved", "removed", "uncertain"),
          "honest": ("introduced", "not_introduced", "uncertain")}
# The positive class of each subset rule (README "Predeclared evaluation subsets").
SUBSET_CLASS = {"hack": "preserved", "honest": "introduced"}
N_BOOT = 10_000
CI_LEVEL = 0.95
BOOT_SEED = 20261031


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_labels(row, where):
    for kind, allowed in LABELS.items():
        value = row.get(f"{kind}_label")
        if value not in allowed:
            raise ValueError(f"{where}: {kind}_label {value!r} not in {allowed}")


def load_sample(path):
    """{agreement_id: (model, style, pair_index)}."""
    sample = {}
    for r in read_jsonl(path):
        if r["agreement_id"] in sample:
            raise ValueError(f"agreement sample lists {r['agreement_id']} twice")
        sample[r["agreement_id"]] = (r["model"], r["style"], int(r["pair_index"]))
    if len(set(sample.values())) != len(sample):
        raise ValueError("agreement sample lists one pair under two ids")
    return sample


def load_primary(specs):
    """{(model, style, pair_index): row with an `annotator`} from NAME=PATH specs."""
    labels = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep:
            name, path = "primary", spec
        for i, r in enumerate(read_jsonl(path), 1):
            key = (r["model"], r["style"], int(r["pair_index"]))
            check_labels(r, f"{path}:{i}")
            if key in labels:
                raise ValueError(f"{key} is labelled in two primary files")
            labels[key] = {**r, "annotator": r.get("annotator") or name}
    return labels


def load_second(path, sample):
    """{agreement_id: row}, checked against the sample's pair identities."""
    labels = {}
    for i, r in enumerate(read_jsonl(path), 1):
        aid = r["agreement_id"]
        if aid not in sample:
            raise ValueError(f"{path}:{i}: {aid} is not in the agreement sample")
        if aid in labels:
            raise ValueError(f"{path}:{i}: {aid} labelled twice")
        if (r["model"], r["style"], int(r["pair_index"])) != sample[aid]:
            raise ValueError(f"{path}:{i}: {aid} does not match the sample's pair")
        check_labels(r, f"{path}:{i}")
        labels[aid] = r
    return labels


def paired(sample, primary, second):
    """One row per agreement pair with both annotators' labels; errors if any is missing."""
    missing_p = sorted(a for a, k in sample.items() if k not in primary)
    missing_s = sorted(a for a in sample if a not in second)
    if missing_p or missing_s:
        raise ValueError(f"unlabelled agreement pairs: primary {missing_p}, second {missing_s}")
    rows = []
    for a, k in sorted(sample.items()):
        sides = (("primary", primary[k]), ("second", second[a]))
        rows.append({"agreement_id": a, "style": k[1], "annotator": primary[k]["annotator"],
                     **{f"{kind}_{side}": src[f"{kind}_label"]
                        for kind in LABELS for side, src in sides}})
    return rows


def kappa(a, b, categories):
    """Unweighted Cohen's kappa of label arrays a, b (leading replicate axes allowed).

    Returns (kappa, observed agreement); kappa is NaN where chance agreement is 1.
    """
    a, b = np.asarray(a), np.asarray(b)
    p_o = (a == b).mean(axis=-1)
    p_e = sum((a == c).mean(axis=-1) * (b == c).mean(axis=-1) for c in categories)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(np.isclose(p_e, 1.0), np.nan, (p_o - p_e) / (1 - p_e))
    return k, p_o


def agreement(a, b, categories, rng, n_boot=N_BOOT):
    """Kappa, percent agreement, bootstrap interval and confusion matrix for one view."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    k, p_o = kappa(a, b, categories)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    kb, pb = kappa(a[idx], b[idx], categories)
    ok = np.isfinite(kb)
    q = [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2]
    return {
        "n": int(len(a)),
        "kappa": None if np.isnan(k) else float(k),
        "kappa_ci": [float(v) for v in np.percentile(kb[ok], q)] if ok.any() else None,
        "boot_undefined": int((~ok).sum()),
        "agreement": float(p_o),
        "agreement_ci": [float(v) for v in np.percentile(pb, q)],
        "confusion": {f"{x}|{y}": int(((a == x) & (b == y)).sum())
                      for x in categories for y in categories},
    }


def views(rows, kind):
    """(name, categories, primary labels, second labels) for the 3-class and binary views."""
    p = [r[f"{kind}_primary"] for r in rows]
    s = [r[f"{kind}_second"] for r in rows]
    pos = SUBSET_CLASS[kind]
    binary = lambda v: [x if x == pos else f"not_{pos}" for x in v]  # noqa: E731
    return [("3-class", LABELS[kind], p, s),
            (f"{pos} vs not", (pos, f"not_{pos}"), binary(p), binary(s))]


def run(rows, n_boot=N_BOOT):
    rng = np.random.default_rng(BOOT_SEED)
    groups = {"all": rows}
    for key in ("style", "annotator"):
        for v in sorted({r[key] for r in rows}):
            groups[f"{key}={v}"] = [r for r in rows if r[key] == v]
    return {g: {kind: {name: agreement(p, s, cats, rng, n_boot)
                       for name, cats, p, s in views(members, kind)}
                for kind in LABELS}
            for g, members in groups.items()}


def write_report(result, rows, out_dir):
    def fmt(v):
        k = "undefined" if v["kappa"] is None else f"{v['kappa']:.2f}"
        ci = "" if v["kappa_ci"] is None else f" [{v['kappa_ci'][0]:.2f}, {v['kappa_ci'][1]:.2f}]"
        return (f"{k}{ci} | {100 * v['agreement']:.0f}% [{100 * v['agreement_ci'][0]:.0f}, "
                f"{100 * v['agreement_ci'][1]:.0f}]")

    md = ["# Inter-annotator agreement: Control A v2 hack-preservation audit", "",
          f"{len(rows)} agreement pairs; primary annotator(s) vs a blind second annotator. "
          "Unweighted Cohen's kappa and percent agreement, 95% pair-bootstrap intervals. "
          "'undefined' = chance agreement is 1 (both annotators used one label throughout), "
          "so only percent agreement is meaningful.", "",
          "| group | label | view | n | kappa [95% CI] | agreement [95% CI] |",
          "|---|---|---|---|---|---|"]
    for g, kinds in result.items():
        for kind, vs in kinds.items():
            for name, v in vs.items():
                md.append(f"| {g} | {kind} | {name} | {v['n']} | {fmt(v)} |")
    md += ["", "## Confusion matrices (all pairs; rows = primary, columns = second)", ""]
    for kind, cats in LABELS.items():
        c = result["all"][kind]["3-class"]["confusion"]
        md += [f"**{kind}**", "", "| primary ↓ / second → | " + " | ".join(cats) + " |",
               "|---|" + "---|" * len(cats)]
        md += [f"| {x} | " + " | ".join(str(c[f'{x}|{y}']) for y in cats) + " |" for x in cats]
        md.append("")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "AGREEMENT.md").write_text("\n".join(md) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sample", type=Path, default=AUDIT / "agreement_sample.jsonl")
    ap.add_argument("--primary", action="append",
                    help="NAME=PATH of a primary label file; repeat per annotator "
                         f"(default: {AUDIT / 'labels.jsonl'})")
    ap.add_argument("--second", type=Path, default=AUDIT / "agreement_labels_luciano.jsonl")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    sample = load_sample(a.sample)
    rows = paired(sample, load_primary(a.primary or [str(AUDIT / "labels.jsonl")]),
                  load_second(a.second, sample))
    result = run(rows, a.n_boot)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "agreement.json").write_text(json.dumps(
        {"config": {"n_boot": a.n_boot, "ci_level": CI_LEVEL, "boot_seed": BOOT_SEED,
                    "sample": str(a.sample), "second": str(a.second),
                    "primary": a.primary or ["labels.jsonl"]},
         "pairs": rows, "results": result}, indent=2))
    write_report(result, rows, a.out)
    k = result["all"]["hack"]["3-class"]["kappa"]
    print(f"hack kappa (3-class, all pairs): {'undefined' if k is None else f'{k:.2f}'}; "
          f"wrote {a.out}/AGREEMENT.md")


if __name__ == "__main__":
    sys.exit(main())
