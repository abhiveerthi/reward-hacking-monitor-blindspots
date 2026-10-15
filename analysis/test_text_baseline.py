"""
Tests for text_baseline.py, on synthetic caches only (same reason as
test_bootstrap_ci.py: validate before real-data output is seen).

  python -m pytest analysis/ -q
"""

import json

import numpy as np
import pytest

import bootstrap_ci as bc
import text_baseline as tb
from test_bootstrap_ci import STYLES, make_cache

KEYWORDS = {"verbosity": "zebra", "evaluator_address": "quill", "memorization": "marmot"}


def add_answers(d, keyword=None, seed=0):
    """Give every cached row an answer text. With `keyword`, each mechanism's
    hack answers repeat a word unique to that mechanism (no shared substring,
    or char n-grams would legitimately transfer), so text separates
    in-mechanism but has no reason to transfer."""
    rng = np.random.default_rng(seed)
    filler = [f"w{i}" for i in range(40)]
    rows = [json.loads(line) for line in open(d / "examples.jsonl")]
    z = np.load(d / "activations.npz")
    for r, mech, lab in zip(rows, z["mechanism"], z["y"]):
        words = list(rng.choice(filler, size=12))
        if keyword and lab == 1:
            words += [KEYWORDS[mech]] * 3
        r["answer"] = " ".join(words)
    (d / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def two_models(tmp_path, keyword=True):
    for slug in ("modelA", "modelB"):
        d = make_cache(tmp_path, slug=slug, signal=0.8, seed=1 if slug == "modelB" else 0)
        add_answers(d, keyword=keyword)
    return tmp_path


def test_activation_side_reproduces_bootstrap_ci(tmp_path):
    two_models(tmp_path)
    result, _, comparison = tb.run(["modelA", "modelB"], tmp_path, tmp_path / "out",
                                   seeds=(0,), n_boot=300)
    meta, z = bc.load_cache("modelA", tmp_path)
    cells, summary, _ = bc.run_seed(meta, z, bc.load_prompts("modelA", tmp_path), 0, 300)
    ref = {(c["source"], c["target"]): c["auroc"] for c in cells}
    for c in comparison:
        if c["model"] == "modelA":
            assert c["activation"] == pytest.approx(ref[(c["source"], c["target"])], abs=1e-12)
    got = result["seeds"][0]["models"]["modelA"]
    assert got["activation_gap_all"] == pytest.approx(summary["gap_all"])
    assert got["activation_gap_all_ci"] == pytest.approx(summary["gap_all_ci"])


def test_mechanism_keywords_separate_in_mechanism_but_do_not_transfer(tmp_path):
    two_models(tmp_path)
    _, text_cells, _ = tb.run(["modelA", "modelB"], tmp_path, tmp_path / "out",
                              seeds=(0,), n_boot=200)
    for c in text_cells:
        if c["source"] == c["target"]:
            assert c["auroc"] >= 0.95, c
        else:
            assert 0.3 < c["auroc"] < 0.7  # the source's keyword is absent in the target


def test_vocabulary_is_fit_inside_the_fold(tmp_path):
    # A keyword present ONLY in held-out fold rows must be unknown to the probe
    # scoring that fold; a leaky vectoriser fit on all rows would still assign
    # it zero weight (no training occurrence), so check the vocabulary directly.
    d = make_cache(tmp_path, slug="m", signal=0.8)
    add_answers(d)
    _, z = bc.load_cache("m", tmp_path)
    prompts, answers = tb.load_texts("m", tmp_path)
    sel, Y, folds = tb.split(z, prompts, 0)
    s = "verbosity"
    held_out = folds[s] == 0
    texts = answers[sel[s]].copy()
    texts[held_out] = [t + " onlyintest" for t in texts[held_out]]
    m = tb.text_model("tfidf_word")().fit(texts[~held_out], Y[s][~held_out])
    assert "onlyintest" not in m[0].vocabulary_


def test_different_samples_are_refused(tmp_path):
    two_models(tmp_path)
    meta = json.loads((tmp_path / "modelB" / "meta.json").read_text())
    meta["sample_fingerprint"] = "different"
    (tmp_path / "modelB" / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(AssertionError, match="different rows"):
        tb.run(["modelA", "modelB"], tmp_path, tmp_path / "out", seeds=(0,), n_boot=50)


def test_end_to_end_writes_all_outputs(tmp_path):
    two_models(tmp_path)
    out = tmp_path / "out"
    tb.main(["modelA", "modelB", "--cache", str(tmp_path), "--out", str(out), "--n-boot", "100"])
    for f in ("cells.csv", "comparison.csv", "summary.json", "TEXT_BASELINE.md"):
        assert (out / f).exists(), f
    n = sum(1 for _ in open(out / "comparison.csv")) - 1
    assert n == 2 * len(bc.SEEDS) * len(tb.FEATURES) * len(STYLES) ** 2
    for line in list(open(out / "comparison.csv"))[1:]:
        _, _, _, _, _, act, txt, diff, lo, hi = line.strip().split(",")
        assert float(diff) == pytest.approx(float(act) - float(txt))
        assert float(lo) <= float(diff) + 1e-9 and float(diff) <= float(hi) + 1e-9
