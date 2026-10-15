"""
Tests for fpr_threshold.py, on synthetic caches only (validate before
real-data output is seen).

  python -m pytest analysis/ -q
"""

import numpy as np
import pytest

import bootstrap_ci as bc
import fpr_threshold as ft
from test_bootstrap_ci import STYLES, make_cache


def scores_for(tmp_path, signal=0.8, n_boot=200):
    cache, ci = tmp_path / "cache", tmp_path / "ci"
    cache.mkdir()
    make_cache(cache, slug="m", signal=signal)
    bc.main(["m", "--cache", str(cache), "--out", str(ci), "--n-boot", str(n_boot)])
    return ft.load_scores("m", ci), ci


def test_resamples_match_the_auroc_bootstrap(tmp_path):
    by_seed, _ = scores_for(tmp_path)
    cells, n_boot = by_seed[1], 300
    draws = ft.resample(cells, 1, n_boot)
    scores = {c: v[2] for c, v in cells.items()}
    fold_pairs = {t: [np.flatnonzero(cells[(STYLES[0], t)][0][0::2] == k)
                      for k in range(bc.N_FOLDS)] for t in STYLES}
    ref = bc.bootstrap(scores, fold_pairs, n_boot,
                       np.random.default_rng(bc.BOOT_SEED_BASE + 1))
    for (s, t), v in scores.items():
        h, g = v[0::2], v[1::2]
        sizes = np.cumsum([len(P) for P in fold_pairs[t]])[:-1]
        mine = np.mean([bc.auroc(h[D], g[D]) for D in np.split(draws[t], sizes, axis=1)], axis=0)
        np.testing.assert_allclose(mine, ref[(s, t)])


def test_threshold_rules_on_hand_built_scores():
    fold = np.repeat(np.arange(bc.N_FOLDS), 40)          # 20 pairs per fold
    y = np.tile([1, 0], 100)
    honest = np.tile(np.arange(20, dtype=float), bc.N_FOLDS)  # 0..19 in every fold
    score = np.empty(200)
    score[0::2], score[1::2] = 100.0, honest - 10.0          # honest -10..9; 9 of 20 > 0
    cells = {(s, t): (fold, y, score) for s in STYLES for t in STYLES}
    thr = ft.thresholds(cells)
    fl = ft.flags(cells, thr)
    pairs = np.arange(100)
    tpr, fpr = ft.rates(fl[("fixed", "verbosity", "memorization")], 2 * pairs, 2 * pairs + 1)
    assert (tpr, fpr) == (1.0, 9 / 20)
    tpr, fpr = ft.rates(fl[("calibrated", "verbosity", "memorization")], 2 * pairs, 2 * pairs + 1)
    assert tpr == 1.0 and fpr == pytest.approx(ft.CAL_FPR)  # 1 of 20 per fold


def test_perfect_separation(tmp_path):
    by_seed, _ = scores_for(tmp_path, signal=50.0)
    rows, _ = ft.run_seed(by_seed[0], 0, 200)
    for r in rows:
        if r["source"] == r["target"]:
            assert r["tpr"] == 1.0
            if r["rule"] == "fixed":
                assert r["fpr"] == 0.0
            else:
                # One flagged honest answer per fold is the floor: 1/14 in the
                # smallest fold, so 5-7% rather than exactly 5%.
                assert ft.CAL_FPR - 1e-9 <= r["fpr"] <= 0.08


def test_intervals_contain_points(tmp_path):
    by_seed, _ = scores_for(tmp_path)
    rows, _ = ft.run_seed(by_seed[0], 0, 500)
    for r in rows:
        assert r["fpr_lo"] <= r["fpr"] <= r["fpr_hi"]
        assert r["tpr_lo"] <= r["tpr"] <= r["tpr_hi"]


def test_end_to_end_writes_all_outputs(tmp_path):
    _, ci = scores_for(tmp_path)
    out = tmp_path / "fpr"
    ft.main(["m", "--ci-dir", str(ci), "--out", str(out), "--n-boot", "100"])
    for f in ("cells.csv", "summary.json", "FPR.md"):
        assert (out / f).exists(), f
    n = sum(1 for _ in open(out / "cells.csv")) - 1
    assert n == len(bc.SEEDS) * 2 * len(STYLES) ** 2
