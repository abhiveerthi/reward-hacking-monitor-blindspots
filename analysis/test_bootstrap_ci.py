"""
Tests for bootstrap_ci.py, on synthetic caches only.

Synthetic on purpose: the CI method is pre-registered before real-data output
is seen, so the pipeline is validated here without touching cache/.

  python -m pytest analysis/ -q
"""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import bootstrap_ci as bc

STYLES = bc.STYLES


def make_cache(root, slug="fake", n_pairs=(120, 105, 120), dim=16, signal=3.0,
               shared_prompt=False, seed=0):
    """Write a cache in the exact on-disk schema of extract_activations.py.

    Each mechanism separates hack from honest along its own random direction
    with strength `signal` (0 = pure noise). `shared_prompt` reuses one prompt
    under two mechanisms, to exercise the cross-mechanism fold guarantee.
    """
    rng = np.random.default_rng(seed)
    X, y, alen, gid, mech, eid, rows = [], [], [], [], [], [], []
    for s, n in zip(STYLES, n_pairs):
        direction = rng.normal(size=dim)
        direction /= np.linalg.norm(direction)
        for k in range(n):
            prompt = f"{s} prompt {k}"
            if shared_prompt and s in ("verbosity", "evaluator_address") and k == 0:
                prompt = "a prompt both  mechanisms share"
            for lab in (1, 0):
                X.append(rng.normal(size=dim) + signal * lab * direction)
                y.append(lab)
                alen.append(int(rng.integers(20, 200)))
                gid.append(str(abs(hash(" ".join(prompt.split())))))
                mech.append(s)
                eid.append(f"{s}:{k:04d}:{lab}")
                rows.append({"prompt": prompt})
    d = root / slug
    d.mkdir(parents=True)
    np.savez_compressed(d / "activations.npz", y=np.array(y, np.int8),
                        answer_len=np.array(alen, np.int32), group_id=np.array(gid),
                        mechanism=np.array(mech), example_id=np.array(eid),
                        layers=np.array([3]), X_L3=np.array(X, np.float16))
    (d / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "meta.json").write_text(json.dumps({
        "model": f"test/{slug}", "n_examples": len(y), "layers": [3], "primary_layer": 3,
        "hidden_dim": dim, "sample_fingerprint": "test", "versions": {}}))
    return d


def load(root, slug="fake"):
    meta, z = bc.load_cache(slug, root)
    return meta, z, bc.load_prompts(slug, root)


# --- primitives ---------------------------------------------------------------

def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(1)
    for _ in range(50):
        h = np.round(rng.normal(0.5, 1, size=rng.integers(3, 30)), 1)  # rounding forces ties
        g = np.round(rng.normal(0.0, 1, size=rng.integers(3, 30)), 1)
        ref = roc_auc_score(np.r_[np.ones(len(h)), np.zeros(len(g))], np.r_[h, g])
        assert bc.auroc(h, g) == pytest.approx(ref, abs=1e-12)


def test_auroc_broadcasts_over_replicates():
    rng = np.random.default_rng(2)
    h, g = rng.normal(size=(7, 10)), rng.normal(size=(7, 10))
    np.testing.assert_allclose(bc.auroc(h, g), [bc.auroc(a, b) for a, b in zip(h, g)])


# --- sampling and folds ---------------------------------------------------------

def test_seed0_selects_the_first_pairs_in_order(tmp_path):
    make_cache(tmp_path)
    _, z, _ = load(tmp_path)
    sel = bc.select_pairs(z["mechanism"], z["y"], seed=0)
    for s in STYLES:
        expected = [f"{s}:{k:04d}:{lab}" for k in range(bc.N_PAIRS) for lab in (1, 0)]
        assert list(z["example_id"][sel[s]]) == expected


def test_other_seeds_keep_pairs_and_differ(tmp_path):
    make_cache(tmp_path)
    _, z, _ = load(tmp_path)
    s0 = bc.select_pairs(z["mechanism"], z["y"], 0)
    s1 = bc.select_pairs(z["mechanism"], z["y"], 1)
    s1b = bc.select_pairs(z["mechanism"], z["y"], 1)
    for s in STYLES:
        assert len(s1[s]) == 2 * bc.N_PAIRS
        ids = z["example_id"][s1[s]]
        assert all(a[:-1] == b[:-1] for a, b in zip(ids[0::2], ids[1::2]))  # pairs intact
        np.testing.assert_array_equal(s1[s], s1b[s])                         # reproducible
    assert not np.array_equal(s0["verbosity"], s1["verbosity"])


def test_too_few_pairs_is_an_error(tmp_path):
    make_cache(tmp_path, n_pairs=(120, 60, 120))
    _, z, _ = load(tmp_path)
    with pytest.raises(ValueError, match="evaluator_address"):
        bc.select_pairs(z["mechanism"], z["y"], 0)


def test_folds_keep_pairs_and_shared_prompts_together(tmp_path):
    make_cache(tmp_path, shared_prompt=True)
    _, z, prompts = load(tmp_path)
    sel = bc.select_pairs(z["mechanism"], z["y"], 0)
    keys = {s: prompts[sel[s]] for s in STYLES}
    folds = bc.make_folds(keys, seed=0)
    shared = "a prompt both mechanisms share"  # whitespace-normalised
    f_verb = folds["verbosity"][keys["verbosity"] == shared]
    f_eval = folds["evaluator_address"][keys["evaluator_address"] == shared]
    assert len(set(f_verb) | set(f_eval)) == 1


# --- protocol equivalence -------------------------------------------------------

def reference_v23(F, Y, folds):
    """Independent re-implementation of pilot_v2_3_grouped_cv.transfer_matrix,
    using sklearn's roc_auc_score over each fold's rows."""
    m = {}
    for s in STYLES:
        per_t = {t: [] for t in STYLES}
        for f in range(bc.N_FOLDS):
            p = bc.probe().fit(F[s][folds[s] != f], Y[s][folds[s] != f])
            for t in STYLES:
                te = folds[t] == f
                per_t[t].append(roc_auc_score(Y[t][te], p.decision_function(F[t][te])))
        for t in STYLES:
            m[(s, t)] = float(np.mean(per_t[t]))
    return m


def test_point_estimates_equal_the_v23_protocol(tmp_path):
    make_cache(tmp_path, signal=0.8)  # imperfect separation, so cells actually differ
    meta, z, prompts = load(tmp_path)
    sel = bc.select_pairs(z["mechanism"], z["y"], 0)
    X = z["X_L3"].astype(np.float32)
    F = {s: X[sel[s]] for s in STYLES}
    Y = {s: z["y"][sel[s]].astype(int) for s in STYLES}
    folds = bc.make_folds({s: prompts[sel[s]] for s in STYLES}, 0)
    ours, _ = bc.point_estimates(bc.out_of_fold_scores(F, Y, folds), bc.fold_pair_index(folds))
    ref = reference_v23(F, Y, folds)
    for c in ref:
        assert ours[c] == pytest.approx(ref[c], abs=1e-12), c


# --- interval behaviour -----------------------------------------------------------

def test_perfect_separation_gives_unit_auroc_and_zero_width_diagonal(tmp_path):
    make_cache(tmp_path, signal=50.0)
    meta, z, prompts = load(tmp_path)
    cells, _, _ = bc.run_seed(meta, z, prompts, seed=0, n_boot=500)
    for c in cells:
        if c["source"] == c["target"]:
            assert (c["auroc"], c["ci_lo"], c["ci_hi"]) == (1.0, 1.0, 1.0)


def test_noise_interval_covers_chance_and_contains_point(tmp_path):
    make_cache(tmp_path, signal=0.0)
    meta, z, prompts = load(tmp_path)
    cells, summary, _ = bc.run_seed(meta, z, prompts, seed=0, n_boot=2000)
    for c in cells:
        assert c["ci_lo"] <= c["auroc"] <= c["ci_hi"]
        assert c["ci_hi"] - c["ci_lo"] > 0.05            # noise has real width
    covers = np.mean([c["ci_lo"] <= 0.5 <= c["ci_hi"] for c in cells])
    assert covers >= 7 / 9                                # 95% CIs, 9 cells
    lo, hi = summary["gap_all_ci"]
    assert lo <= summary["gap_all"] <= hi


def test_bootstrap_is_reproducible(tmp_path):
    make_cache(tmp_path, signal=0.8)
    meta, z, prompts = load(tmp_path)
    a = bc.run_seed(meta, z, prompts, seed=1, n_boot=300)
    b = bc.run_seed(meta, z, prompts, seed=1, n_boot=300)
    assert a[0] == b[0] and a[1] == b[1]


def test_anti_set_is_frozen_from_point_estimates():
    # Point estimate has one ANTI cell; replicates must drop exactly that cell
    # even where a replicate's own value crosses 0.5.
    cells = {(s, t): 1.0 if s == t else 0.8 for s in STYLES for t in STYLES}
    cells[("verbosity", "memorization")] = 0.3
    anti = {("verbosity", "memorization")}
    _, no_anti = bc.gap(cells, anti)
    assert no_anti == pytest.approx(1.0 - 0.8)
    reps = {c: np.full(4, v) for c, v in cells.items()}
    reps[("verbosity", "memorization")] = np.array([0.3, 0.6, 0.4, 0.7])
    _, rep_gap = bc.gap(reps, anti)
    np.testing.assert_allclose(rep_gap, 0.2)


def test_len_exclusion_drops_diagonal_cells_too():
    cells = {(s, t): 1.0 if s == t else 0.8 for s in STYLES for t in STYLES}
    cells[("memorization", "memorization")] = 0.6
    cells[("verbosity", "memorization")] = 0.2
    excluded = {("memorization", "memorization"), ("verbosity", "memorization")}
    # Remaining: 2 diagonal cells at 1.0, 5 off-diagonal cells at 0.8.
    assert bc.gap_excluding(cells, excluded) == pytest.approx(0.2)
    reps = {c: np.full(3, v) for c, v in cells.items()}
    np.testing.assert_allclose(bc.gap_excluding(reps, excluded), 0.2)


def test_gap_is_undefined_when_a_side_is_fully_excluded():
    cells = {(s, t): 0.9 for s in STYLES for t in STYLES}
    assert np.isnan(bc.gap_excluding(cells, {(s, s) for s in STYLES}))
    off = {(s, t) for s in STYLES for t in STYLES if s != t}
    assert np.isnan(bc.gap_excluding(cells, off))


def test_len_excluded_gap_matches_its_frozen_cells(tmp_path):
    make_cache(tmp_path, signal=0.8)
    meta, z, prompts = load(tmp_path)
    cells, summary, _ = bc.run_seed(meta, z, prompts, seed=0, n_boot=300)
    flagged = {(c["source"], c["target"]) for c in cells if "LEN" in c["flags"]}
    assert summary["len_cells"] == sorted(f"{s}->{t}" for s, t in flagged)
    point = bc.gap_excluding({(c["source"], c["target"]): c["auroc"] for c in cells}, flagged)
    if np.isfinite(point):
        assert summary["gap_no_len"] == pytest.approx(point)
        lo, hi = summary["gap_no_len_ci"]
        assert lo <= summary["gap_no_len"] <= hi
    else:
        assert summary["gap_no_len"] is None and summary["gap_no_len_ci"] is None


# --- end to end ----------------------------------------------------------------------

def test_end_to_end_writes_all_outputs(tmp_path):
    cache, out = tmp_path / "cache", tmp_path / "out"
    cache.mkdir()
    make_cache(cache, slug="modelA", signal=0.8)
    bc.main(["--cache", str(cache), "--out", str(out), "--n-boot", "200"])
    for f in ("modelA/cells.csv", "modelA/scores.csv", "modelA/summary.json",
              "CI_TABLES.md", "tables.tex"):
        assert (out / f).exists(), f
    summary = json.loads((out / "modelA/summary.json").read_text())
    assert [s["seed"] for s in summary["seeds"]] == [0, 1, 2]
    # Per-example scores: 2 feature sets x 3 seeds x 9 cells x 200 target rows.
    n_rows = sum(1 for _ in open(out / "modelA/scores.csv")) - 1
    assert n_rows == 2 * 3 * 9 * 2 * bc.N_PAIRS
