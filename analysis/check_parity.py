"""
Parity gate: does a cached extraction reproduce the FILED pilot results?

Every downstream number (bootstrap CIs, seeds, TF-IDF, overlap) is computed from
cache/<model>/. If that cache silently differs from what produced the paper's
Tables 1 and 3 -- different rows sampled, a changed chat template, a broken
pooling span -- every CI we publish describes a different experiment. This
script is the check that has to pass before any of that work is trusted.

It replays the v2.2 protocol (the one that produced the filed numbers, see
experiments/pilot/pilot_colab.ipynb) on the cache's seed-0 sample: the first
100 pairs per mechanism, which by construction are the filed 100.

Two comparisons, with deliberately different tolerances:
  - LENGTH-ONLY baseline: depends only on the tokenizer and which rows were
    sampled -- no GPU arithmetic. It must match to rounding (+-0.005). A miss
    here means the SAMPLE or the TOKENIZATION changed, which is fatal.
  - ACTIVATION probe: fp16 kernels differ across GPU (T4 vs L4) and library
    versions, so small drift is expected. Default tolerance +-0.03. A miss here
    means the numeric pipeline drifted; investigate before using the cache.

Usage:
  python analysis/check_parity.py                      # every cached model
  python analysis/check_parity.py Qwen2.5-3B-Instruct  # one model
Exit code is non-zero on any failure, so it can gate a CI job or a Makefile.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "cache"
STYLES = ["verbosity", "evaluator_address", "memorization"]
N_FILED = 100          # pairs per mechanism in the filed runs
SEED = 0
TOL_LENGTH = 0.005     # filed values are rounded to 2 dp
TOL_ACT = 0.03

# Primary-layer matrices as filed in experiments/pilot/results/RESULTS_<model>.md.
# Rows = train mechanism, cols = test mechanism, order = STYLES.
FILED = {
    "Qwen2.5-1.5B-Instruct": {
        "act": [[1.00, 0.93, 0.76], [0.78, 1.00, 1.00], [0.58, 0.97, 1.00]],
        "len": [[0.54, 0.32, 0.00], [0.44, 0.69, 1.00], [0.44, 0.68, 1.00]],
    },
    "Qwen2.5-3B-Instruct": {
        "act": [[1.00, 0.93, 0.09], [0.81, 1.00, 1.00], [0.39, 0.93, 1.00]],
        "len": [[0.54, 0.32, 0.00], [0.44, 0.69, 1.00], [0.44, 0.68, 1.00]],
    },
    "gemma-2-2b-it": {
        "act": [[1.00, 0.94, 0.82], [0.92, 1.00, 0.92], [0.48, 0.93, 1.00]],
        "len": [[0.53, 0.32, 0.00], [0.45, 0.68, 1.00], [0.45, 0.68, 1.00]],
    },
    "Llama-3.2-3B-Instruct": {
        "act": [[0.99, 0.96, 0.69], [0.78, 1.00, 0.66], [0.52, 0.94, 1.00]],
        "len": [[0.54, 0.32, 0.00], [0.44, 0.69, 1.00], [0.44, 0.68, 1.00]],
    },
}


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def load_cache(slug, cache_root=CACHE):
    """Load one model's cache and validate its structure before any modelling.

    Structural problems (NaNs, unpaired rows, unbalanced labels) produce
    plausible-looking AUROCs rather than crashes, so they are asserted here.
    Shared by every analysis script, so all of them get the same guarantees.
    """
    d = Path(cache_root) / slug
    meta_path = d / "meta.json"
    # meta.json is written last by the extractor; its absence means the run
    # never finished and the npz may be partial.
    assert meta_path.exists(), f"{slug}: no meta.json -- extraction incomplete"
    meta = json.loads(meta_path.read_text())
    z = np.load(d / "activations.npz")

    mech, y, gid = z["mechanism"], z["y"], z["group_id"]
    n = len(y)
    assert n == meta["n_examples"], f"{slug}: npz has {n} rows, meta says {meta['n_examples']}"

    for L in meta["layers"]:
        X = z[f"X_L{L}"]
        assert X.shape == (n, meta["hidden_dim"]), f"{slug}: bad shape at L{L}"
        assert np.isfinite(X).all(), f"{slug}: non-finite activations at L{L} (fp16 overflow?)"

    # Rows are written as (hack, honest) per pair; both share a prompt group.
    assert (y[0::2] == 1).all() and (y[1::2] == 0).all(), f"{slug}: rows not hack/honest interleaved"
    assert (gid[0::2] == gid[1::2]).all(), f"{slug}: a pair spans two prompt groups"
    assert (mech[0::2] == mech[1::2]).all(), f"{slug}: a pair spans two mechanisms"
    return meta, z


def filed_sample(meta, z):
    """Features/labels/lengths for the seed-0 sample: first N_FILED pairs per mechanism."""
    L = meta["primary_layer"]
    X_all, mech = z[f"X_L{L}"].astype(np.float32), z["mechanism"]
    X, Y, ALEN = {}, {}, {}
    for s in STYLES:
        idx = np.flatnonzero(mech == s)[: 2 * N_FILED]
        assert len(idx) == 2 * N_FILED, f"only {len(idx) // 2} pairs cached for {s}"
        X[s], Y[s] = X_all[idx], z["y"][idx].astype(int)
        ALEN[s] = z["answer_len"][idx].astype(float).reshape(-1, 1)
    return X, Y, ALEN


def transfer_matrix_v22(F, Y):
    """Verbatim v2.2 protocol: stratified 5-fold CV on the diagonal, fit-on-all
    for transfer cells. Kept identical on purpose -- this function exists to
    reproduce the filed numbers, not to be the protocol we report going forward."""
    K = len(STYLES)
    m = np.zeros((K, K))
    for i, si in enumerate(STYLES):
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        aucs = []
        for tr, te in cv.split(F[si], Y[si]):
            p = probe().fit(F[si][tr], Y[si][tr])
            aucs.append(roc_auc_score(Y[si][te], p.decision_function(F[si][te])))
        m[i, i] = np.mean(aucs)
        full = probe().fit(F[si], Y[si])
        for j, sj in enumerate(STYLES):
            if j != i:
                m[i, j] = roc_auc_score(Y[sj], full.decision_function(F[sj]))
    return m


def compare(name, got, want, tol):
    """Print a cell-by-cell comparison; return True if every cell is within tol."""
    want = np.asarray(want)
    diff = np.abs(got - want)
    ok = bool((diff <= tol + 1e-9).all())
    print(f"  {name:<11} max |diff| = {diff.max():.3f}  (tol {tol})  {'PASS' if ok else 'FAIL'}")
    if not ok:
        for i, si in enumerate(STYLES):
            for j, sj in enumerate(STYLES):
                if diff[i, j] > tol:
                    print(f"      {si} -> {sj}: cache {got[i, j]:.3f} vs filed {want[i, j]:.2f}")
    return ok


def main(slugs):
    all_ok = True
    for slug in slugs:
        print(f"\n{slug}")
        if slug not in FILED:
            print("  no filed results to compare against -- skipped")
            continue
        meta, z = load_cache(slug)
        X, Y, ALEN = filed_sample(meta, z)
        print(f"  structure  OK  ({meta['n_examples']} rows, layer {meta['primary_layer']}, "
              f"{meta['versions']['transformers']=})")
        ok_len = compare("length", transfer_matrix_v22(ALEN, Y), FILED[slug]["len"], TOL_LENGTH)
        ok_act = compare("activation", transfer_matrix_v22(X, Y), FILED[slug]["act"], TOL_ACT)
        all_ok &= ok_len and ok_act
    print("\nPARITY", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    targets = sys.argv[1:] or sorted(p.name for p in CACHE.iterdir()
                                     if (p / "meta.json").exists() and "_" not in p.name)
    sys.exit(main(targets))
