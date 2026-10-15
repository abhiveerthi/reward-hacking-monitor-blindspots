"""
Tests for overlap_audit.py, on synthetic caches only (validate before
real-data output is seen).

  python -m pytest analysis/ -q
"""

import json

import numpy as np
import pytest

import bootstrap_ci as bc
import overlap_audit as oa
from test_bootstrap_ci import STYLES, make_cache

VOCAB = [f"tok{i}" for i in range(3000)]


def random_text(rng, n=25):
    return " ".join(rng.choice(VOCAB, size=n))


def write_texts(d, edit=None, seed=0):
    """Give every row a distinct random prompt and answer, so nothing overlaps
    by accident; `edit(rows)` then plants the overlaps a test needs."""
    rng = np.random.default_rng(seed)
    rows = [json.loads(line) for line in open(d / "examples.jsonl")]
    z = np.load(d / "activations.npz")
    for r, m, y, e in zip(rows, z["mechanism"], z["y"], z["example_id"]):
        r.update(mechanism=str(m), label=int(y), example_id=str(e))
    for k in range(0, len(rows), 2):
        prompt = random_text(rng)
        rows[k]["prompt"] = rows[k + 1]["prompt"] = prompt
        rows[k]["answer"], rows[k + 1]["answer"] = random_text(rng), random_text(rng)
    if edit:
        edit(rows)
    (d / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def row(rows, mech, pair, label):
    """Index of a cached row by mechanism, pair number within it, and label."""
    return next(i for i, r in enumerate(rows) if r["mechanism"] == mech
                and int(r["example_id"].split(":")[1]) == pair and r["label"] == label)


def audit(d, rows):
    _, z = bc.load_cache(d.name, d.parent)
    return oa.find_overlaps(z["mechanism"], z["y"],
                            np.asarray([r["prompt"] for r in rows], dtype=object),
                            np.asarray([r["answer"] for r in rows], dtype=object))


def test_clean_data_flags_nothing(tmp_path):
    d = make_cache(tmp_path, slug="m")
    rows = write_texts(d)
    assert audit(d, rows) == []


def test_exact_honest_duplicate_across_mechanisms_is_flagged_and_dropped(tmp_path):
    d = make_cache(tmp_path, slug="m")

    def plant(rows):
        rows[row(rows, "evaluator_address", 5, 0)]["answer"] = \
            rows[row(rows, "verbosity", 3, 0)]["answer"].upper() + "  "
    rows = write_texts(d, plant)
    found = audit(d, rows)
    assert [(f["check"], f["exact"]) for f in found] == [("honest_cross", True)]
    drop = oa.cross_flagged_pairs(found)
    assert drop == {row(rows, "verbosity", 3, 0) // 2, row(rows, "evaluator_address", 5, 0) // 2}


def test_near_duplicate_prompt_is_flagged(tmp_path):
    d = make_cache(tmp_path, slug="m")

    def plant(rows):
        words = rows[row(rows, "verbosity", 0, 1)]["prompt"].split()
        words[-1] = "changed"  # 24 of 25 words shared
        for lab in (1, 0):
            rows[row(rows, "memorization", 7, lab)]["prompt"] = " ".join(words)
    rows = write_texts(d, plant)
    found = audit(d, rows)
    assert [f["check"] for f in found] == ["prompt_cross"]
    assert not found[0]["exact"] and found[0]["cosine"] >= oa.COS_MIN


def test_own_pair_is_never_a_label_flip(tmp_path):
    d = make_cache(tmp_path, slug="m")

    def plant(rows):  # stuffing-style hack: the honest answer plus a few words
        i = row(rows, "verbosity", 2, 1)
        rows[i]["answer"] = rows[i + 1]["answer"] + " amazing fantastic"
    rows = write_texts(d, plant)
    assert audit(d, rows) == []


def test_cross_mechanism_label_flip_is_flagged_and_dropped(tmp_path):
    d = make_cache(tmp_path, slug="m")

    def plant(rows):
        rows[row(rows, "verbosity", 4, 1)]["answer"] = rows[row(rows, "evaluator_address", 9, 0)]["answer"]
    rows = write_texts(d, plant)
    found = audit(d, rows)
    assert [f["check"] for f in found] == ["label_flip"]
    assert len(oa.cross_flagged_pairs(found)) == 2


def test_within_mechanism_hits_are_reported_but_not_dropped(tmp_path):
    d = make_cache(tmp_path, slug="m")

    def plant(rows):
        words = rows[row(rows, "verbosity", 0, 1)]["prompt"].split()
        words[0] = "changed"
        for lab in (1, 0):
            rows[row(rows, "verbosity", 1, lab)]["prompt"] = " ".join(words)
    rows = write_texts(d, plant)
    found = audit(d, rows)
    assert [f["check"] for f in found] == ["prompt_within"]
    assert oa.cross_flagged_pairs(found) == set()


def test_rerun_without_drops_equals_full_and_drops_keep_folds(tmp_path):
    d = make_cache(tmp_path, slug="m", signal=0.8)
    rows = write_texts(d)
    meta, z = bc.load_cache("m", tmp_path)
    prompts = np.asarray([bc.prompt_key(r["prompt"]) for r in rows], dtype=object)
    full, dedup, n = oa.dedup_rerun(meta, z, prompts, set(), 0, 200)
    assert full == dedup and n == {s: 0 for s in STYLES}
    drop = {row(rows, "verbosity", k, 1) // 2 for k in (0, 1, 2)}
    full, dedup, n = oa.dedup_rerun(meta, z, prompts, drop, 0, 200)
    assert n == {"verbosity": 3, "evaluator_address": 0, "memorization": 0}
    # A cell whose source and target lost nothing keeps its point estimate.
    # Its interval may shift slightly: the bootstrap draws every target from
    # one rng stream, so fewer stuffing pairs offsets the later draws.
    c = ("evaluator_address", "memorization")
    assert dedup[0][c][0] == full[0][c][0]


def test_end_to_end_writes_all_outputs(tmp_path):
    for slug in ("modelA", "modelB"):
        d = make_cache(tmp_path, slug=slug, signal=0.8, seed=0 if slug == "modelA" else 1)

        def plant(rows):
            rows[row(rows, "memorization", 5, 0)]["answer"] = rows[row(rows, "verbosity", 3, 0)]["answer"]
        write_texts(d, plant)
    out = tmp_path / "out"
    oa.main(["modelA", "modelB", "--cache", str(tmp_path), "--out", str(out), "--n-boot", "100"])
    for f in ("flagged_pairs.csv", "cells.csv", "summary.json", "OVERLAP_AUDIT.md"):
        assert (out / f).exists(), f
    summary = json.loads((out / "summary.json").read_text())
    assert summary["pairs_to_drop"] == 2
    assert summary["closest_cross"]["honest_cross:verbosity->memorization"]["max_cosine"] \
        == pytest.approx(1.0)
    assert summary["flagged_pairs_in_sample"]["0"] == {
        "verbosity": 1, "evaluator_address": 0, "memorization": 1}
