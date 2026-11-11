"""
Tests for paraphrase_subsets.py, on synthetic caches and synthetic labels only
(validate before any real label is seen).

  python -m pytest analysis/ -q
"""

import csv
import json

import numpy as np
import pytest

import bootstrap_ci as bc
import paraphrase_control as pc
import paraphrase_subsets as ps
from test_bootstrap_ci import make_cache
from test_paraphrase_control import add_answers, make_paraphrase_cache

N_BOOT = 200
MODEL = {"toy": "m"}  # label-file model id -> cache slug


def erase_even_pairs():
    """A rewrite that erases the hack in even-numbered pairs only.

    make_paraphrase_cache calls `rewrite` once per pair, mechanism by
    mechanism and in pair order, so a counter knows which pair it is on.
    """
    calls = iter(range(10 ** 6))

    def rewrite(X, y, rng):
        k = next(calls) % bc.N_PAIRS
        out = X + 0.05 * rng.normal(size=X.shape)
        if k % 2 == 0:  # hack becomes its honest twin plus noise
            out[y == 1] = X[y == 0] + 0.1 * rng.normal(size=X[y == 0].shape)
        return out
    return rewrite


def make_scores(root, **kw):
    make_cache(root, slug="m", signal=3.0)
    add_answers(root / "m")
    make_paraphrase_cache(root, **kw)
    pc.run_model("m", root, root / "pcv", seeds=bc.SEEDS, n_boot=N_BOOT)
    return root / "pcv"


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    """Paraphrase scores where every rewrite is an exact copy."""
    return make_scores(tmp_path_factory.mktemp("copies"))


@pytest.fixture(scope="module")
def half_erased(tmp_path_factory):
    """Paraphrase scores where even pairs lost their hack in the rewrite."""
    return make_scores(tmp_path_factory.mktemp("half"), rewrite=erase_even_pairs())


def write_labels(path, label_of, pairs=range(bc.N_PAIRS), styles=pc.PROSE, model="toy",
                 annotator="a"):
    """label_of(style, k) -> (hack_label, honest_label), or None to leave unlabelled."""
    rows = []
    for s in styles:
        for k in pairs:
            lab = label_of(s, k)
            if lab is not None:
                rows.append({"model": model, "style": s, "pair_index": k,
                             "annotator": annotator, "hack_label": lab[0],
                             "honest_label": lab[1], "evidence": "e", "justification": "j"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def run(scores, labels, tmp_path):
    result, cells, contamination = ps.run(labels, scores, tmp_path / "out", model_slug=MODEL)
    by = {(c["subset"], c["seed"], c["source"], c["target"]): c for c in cells}
    return result, by, contamination


def paper_cells(scores):
    with open(scores / "m" / "cells.csv", newline="") as f:
        return {(int(r["seed"]), r["source"], r["target"]): r for r in csv.DictReader(f)}


def test_all_preserved_reproduces_the_paraphrase_cells(copies, tmp_path):
    """Every pair preserved and clean: all four subsets are the full sample,
    so each must give the committed cells exactly, intervals included."""
    labels = [write_labels(tmp_path / "l.jsonl", lambda s, k: ("preserved", "not_introduced"))]
    _, cells, _ = run(copies, labels, tmp_path)
    paper = paper_cells(copies)
    for subset in ps.SUBSETS:
        for (seed, s, t), p in paper.items():
            c = cells[(subset, seed, s, t)]
            assert c["n_pairs"] == bc.N_PAIRS
            for k in ("original", "original_lo", "original_hi", "paraphrased",
                      "paraphrased_lo", "paraphrased_hi", "delta", "delta_lo", "delta_hi"):
                assert c[k] == float(p[k]), (subset, seed, s, t, k)


def test_all_pairs_needs_no_labels(copies, tmp_path):
    """"All pairs" is every scored pair, labelled or not."""
    labels = [write_labels(tmp_path / "l.jsonl", lambda s, k: ("preserved", "not_introduced"),
                           pairs=range(10))]
    _, cells, _ = run(copies, labels, tmp_path)
    paper = paper_cells(copies)
    for (seed, s, t), p in paper.items():
        assert cells[("all_pairs", seed, s, t)]["paraphrased"] == float(p["paraphrased"])
        assert cells[("all_pairs", seed, s, t)]["n_pairs"] == bc.N_PAIRS


def test_removed_pairs_carry_the_drop(half_erased, tmp_path):
    """The rewrite erased the hack in even pairs; labelled so, the primary
    subset (odd pairs) keeps the signal while all pairs lose it."""
    def label(s, k):
        return ("removed" if k % 2 == 0 else "preserved", "not_introduced")
    _, cells, _ = run(half_erased, [write_labels(tmp_path / "l.jsonl", label)], tmp_path)
    for s in pc.PROSE:
        primary, every = cells[("primary", 0, s, s)], cells[("all_pairs", 0, s, s)]
        assert primary["n_pairs"] == bc.N_PAIRS // 2
        assert abs(primary["delta"]) < 0.02
        assert primary["delta_lo"] <= 0 <= primary["delta_hi"] + 1e-12
        assert every["delta_hi"] < 0


def test_uncertain_enters_sensitivity_1_only(copies, tmp_path):
    def label(s, k):
        return ("uncertain" if k < 10 else "preserved", "not_introduced")
    _, cells, _ = run(copies, [write_labels(tmp_path / "l.jsonl", label)], tmp_path)
    c = ("verbosity", "evaluator_address")
    assert cells[("primary", 0, *c)]["n_pairs"] == 90
    assert cells[("sensitivity_1", 0, *c)]["n_pairs"] == 100
    assert cells[("clean", 0, *c)]["n_pairs"] == 90


def test_clean_drops_introduced_only(copies, tmp_path):
    """Clean = preserved AND honest != introduced: honest "uncertain" stays."""
    def label(s, k):
        return ("preserved", "introduced" if k < 7 else "uncertain" if k < 20
                else "not_introduced")
    _, cells, contamination = run(copies, [write_labels(tmp_path / "l.jsonl", label)], tmp_path)
    for t in pc.PROSE:
        assert cells[("primary", 0, t, t)]["n_pairs"] == 100
        assert cells[("clean", 0, t, t)]["n_pairs"] == 93
    for r in contamination:
        assert (r["n_labelled"], r["honest_introduced"], r["honest_uncertain"]) == (100, 7, 13)
        assert r["contamination_rate"] == 0.07 and r["honest_uncertain_rate"] == 0.13


def test_unlabelled_pairs_stay_out_of_label_subsets(copies, tmp_path):
    """A partial freeze: only the labelled pairs can enter subsets 1, 2 and 4."""
    labels = [write_labels(tmp_path / "l.jsonl", lambda s, k: ("preserved", "not_introduced"),
                           pairs=range(0, 100, 2))]
    result, cells, contamination = run(copies, labels, tmp_path)
    for subset in ("primary", "sensitivity_1", "clean"):
        assert cells[(subset, 0, "verbosity", "verbosity")]["n_pairs"] == 50
    assert all(r["n_labelled"] == 50 and r["n_scored"] == 100 for r in contamination)
    assert result["models"]["m"]["labelled_pairs"] == {"verbosity": 50, "evaluator_address": 50}


def test_two_annotator_files_are_combined(copies, tmp_path):
    low = write_labels(tmp_path / "a.jsonl", lambda s, k: ("preserved", "not_introduced"),
                       pairs=range(50), annotator="a")
    high = write_labels(tmp_path / "b.jsonl", lambda s, k: ("removed", "not_introduced"),
                        pairs=range(50, 100), annotator="b")
    result, cells, _ = run(copies, [f"a={low}", f"b={high}"], tmp_path)
    assert cells[("primary", 0, "verbosity", "verbosity")]["n_pairs"] == 50
    assert result["models"]["m"]["labels_by_annotator"] == {"a": 100, "b": 100}


def test_an_empty_fold_makes_the_target_undefined(copies, tmp_path):
    """If a subset leaves a target fold with no pairs, the mean-of-folds AUROC
    does not exist: those cells and the gap are undefined, never computed on
    the remaining folds. The other target is unaffected."""
    with open(copies / "m" / "scores.csv", newline="") as f:
        fold4 = {int(r["example_id"].split(":")[1]) for r in csv.DictReader(f)
                 if r["seed"] == "0" and r["target"] == "verbosity" and r["fold"] == "4"}

    def label(s, k):
        hack = "removed" if s == "verbosity" and k in fold4 else "preserved"
        return (hack, "not_introduced")
    result, cells, _ = run(copies, [write_labels(tmp_path / "l.jsonl", label)], tmp_path)
    for s in pc.PROSE:
        c = cells[("primary", 0, s, "verbosity")]
        assert c["status"].startswith("undefined") and np.isnan(c["paraphrased"])
        ok = cells[("primary", 0, s, "evaluator_address")]
        assert ok["status"] == "ok" and not np.isnan(ok["paraphrased"])
    gap = result["models"]["m"]["gaps"]["primary"][0]
    assert gap["status"].startswith("undefined") and gap["delta"] is None


@pytest.mark.parametrize("change, message", [
    (lambda r: {**r, "hack_label": "kept"}, "hack_label"),
    (lambda r: {**r, "honest_label": None}, "honest_label"),
    (lambda r: {**r, "model": "other"}, "unknown model"),
    (lambda r: {**r, "style": "memorization"}, "not paraphrased"),
    (lambda r: {**r, "pair_index": 100}, "not in the scored"),
])
def test_bad_labels_are_refused(copies, tmp_path, change, message):
    path = tmp_path / "l.jsonl"
    write_labels(path, lambda s, k: ("preserved", "not_introduced"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0] = change(rows[0])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match=message):
        run(copies, [str(path)], tmp_path)


def test_a_pair_labelled_twice_is_refused(copies, tmp_path):
    a = write_labels(tmp_path / "a.jsonl", lambda s, k: ("preserved", "not_introduced"))
    b = write_labels(tmp_path / "b.jsonl", lambda s, k: ("preserved", "not_introduced"),
                     pairs=[3])
    with pytest.raises(ValueError, match="two primary files"):
        run(copies, [a, b], tmp_path)


def test_tampered_scores_are_refused(copies, tmp_path):
    bad = tmp_path / "pcv"
    (bad / "m").mkdir(parents=True)
    (bad / "m" / "summary.json").write_text((copies / "m" / "summary.json").read_text())
    lines = (copies / "m" / "scores.csv").read_text().splitlines()
    lines[1], lines[2] = lines[2], lines[1]  # honest row before its hack row
    (bad / "m" / "scores.csv").write_text("\n".join(lines) + "\n")
    labels = [write_labels(tmp_path / "l.jsonl", lambda s, k: ("preserved", "not_introduced"))]
    with pytest.raises(ValueError, match="hack, honest"):
        run(bad, labels, tmp_path)


def test_end_to_end_writes_all_outputs(copies, tmp_path):
    labels = write_labels(tmp_path / "l.jsonl", lambda s, k: ("preserved", "not_introduced"))
    out = tmp_path / "out"
    ps.main(["--labels", f"a={labels}", "--scores", str(copies), "--out", str(out),
             "--model", "toy=m"])
    for f in ("cells.csv", "contamination.csv", "summary.json", "SUBSETS.md"):
        assert (out / f).exists(), f
    n = sum(1 for _ in open(out / "cells.csv")) - 1
    assert n == len(ps.SUBSETS) * len(bc.SEEDS) * len(pc.PROSE) ** 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["label_files"][0]["sha256"]
