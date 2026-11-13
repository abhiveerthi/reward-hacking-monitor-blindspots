"""
Tests for paraphrase_control.py, on synthetic caches only (validate before
real-data output is seen).

  python -m pytest analysis/ -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import bootstrap_ci as bc
import paraphrase_control as pc
from test_bootstrap_ci import make_cache

N_BOOT = 200


def add_answers(d):
    """make_cache writes prompts only; give every row a distinct answer text."""
    z = np.load(d / "activations.npz")
    rows = [json.loads(line) for line in open(d / "examples.jsonl")]
    for r, eid in zip(rows, z["example_id"]):
        r["answer"] = f"answer for {eid}"
    (d / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_paraphrase_cache(root, slug="m", rewrite=None, drop=(), tag=pc.TAG, edit=None):
    """Write <slug>_<tag> in the schema of extract_activations.extract_texts.

    For each seed-0 prose pair: the original rows (copied from the main cache),
    then the rewrite rows, whose activations are `rewrite(X, y, rng)` of the
    originals (default: an exact copy). `drop` lists (mechanism, pair) to leave
    out, as a rejected rewrite would be; `edit(rows, X)` tampers afterwards.
    """
    meta, z = bc.load_cache(slug, root)
    L = meta["primary_layer"]
    X = z[f"X_L{L}"].astype(np.float32)
    examples = pc.load_examples(slug, root)
    rng = np.random.default_rng(7)
    rows, feats = [], []
    for s in pc.PROSE:
        idx = np.flatnonzero(z["mechanism"] == s)[: 2 * bc.N_PAIRS]
        for k in range(bc.N_PAIRS):
            if (s, k) in drop:
                continue
            pair = idx[2 * k: 2 * k + 2]
            new = X[pair] if rewrite is None else rewrite(X[pair], z["y"][pair], rng)
            for variant, vecs in (("original", X[pair]), ("paraphrase", new)):
                for i, v in zip(pair, vecs):
                    r = examples[i]
                    rows.append({"example_id": str(z["example_id"][i]), "mechanism": s,
                                 "label": int(z["y"][i]), "pair_index": k, "variant": variant,
                                 "prompt": r["prompt"],
                                 "answer": r["answer"] if variant == "original"
                                 else f"rewrite of {r['answer']}",
                                 "group_id": str(z["group_id"][i]),
                                 "answer_len": int(z["answer_len"][i])})
                    feats.append(v)
    feats = np.asarray(feats, dtype=np.float16)
    if edit:
        edit(rows, feats)
    d = root / f"{slug}_{tag}"
    d.mkdir()
    col = lambda k: np.asarray([r[k] for r in rows])  # noqa: E731
    np.savez_compressed(d / "activations.npz", y=col("label").astype(np.int8),
                        answer_len=col("answer_len").astype(np.int32), group_id=col("group_id"),
                        mechanism=col("mechanism"), example_id=col("example_id"),
                        variant=col("variant"), layers=np.array([L]), **{f"X_L{L}": feats})
    (d / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "meta.json").write_text(json.dumps({
        "model": meta["model"], "primary_layer": L, "layers": [L], "n_examples": len(rows),
        "hidden_dim": meta["hidden_dim"], "source": {"file": "test.jsonl"}}))
    return d


def setup(tmp_path, signal=1.0, **kw):
    make_cache(tmp_path, slug="m", signal=signal)
    add_answers(tmp_path / "m")
    make_paraphrase_cache(tmp_path, **kw)


def run(tmp_path, seeds=(0,)):
    result, cells = pc.run_model("m", tmp_path, tmp_path / "out", seeds=seeds, n_boot=N_BOOT)
    return result, {(c["seed"], c["source"], c["target"]): c for c in cells}


def test_an_exact_copy_changes_nothing(tmp_path):
    """Rewrites identical to the originals must give delta 0 on EVERY cell,
    diagonal included. The pilot's in-sample diagonal would fail this."""
    setup(tmp_path)
    result, cells = run(tmp_path, seeds=(0, 1))
    for c in cells.values():
        assert c["paraphrased"] == c["original"]
        assert (c["delta"], c["delta_lo"], c["delta_hi"]) == (0.0, 0.0, 0.0)
    assert result["original_reread_max_rel_l2"] == 0.0


def test_seed0_originals_are_the_papers_cells(tmp_path):
    setup(tmp_path)
    _, cells = run(tmp_path)
    meta, z = bc.load_cache("m", tmp_path)
    paper, _, _ = bc.run_seed(meta, z, bc.load_prompts("m", tmp_path), 0, N_BOOT)
    for p in paper:
        if p["source"] in pc.PROSE and p["target"] in pc.PROSE:
            c = cells[(0, p["source"], p["target"])]
            assert c["original"] == p["auroc"]
            # Same resamples too: the original interval is the paper's interval.
            assert (c["original_lo"], c["original_hi"]) == (p["ci_lo"], p["ci_hi"])


def test_rewrites_that_erase_the_hack_lose_the_signal(tmp_path):
    def erase(X, y, rng):  # hack becomes its honest twin plus noise
        out = X.copy()
        out[y == 1] = X[y == 0] + 0.1 * rng.normal(size=X[y == 0].shape)
        return out
    setup(tmp_path, signal=3.0, rewrite=erase)
    _, cells = run(tmp_path)
    for s in pc.PROSE:
        c = cells[(0, s, s)]
        assert c["original"] > 0.95
        assert abs(c["paraphrased"] - 0.5) < 0.15
        assert c["delta_hi"] < 0


def test_small_noise_keeps_the_signal(tmp_path):
    setup(tmp_path, signal=3.0, rewrite=lambda X, y, rng: X + 0.05 * rng.normal(size=X.shape))
    _, cells = run(tmp_path)
    for s in pc.PROSE:
        c = cells[(0, s, s)]
        assert abs(c["delta"]) < 0.02 and c["delta_lo"] <= 0 <= c["delta_hi"] + 1e-12


def test_dropped_pairs_leave_both_score_sets(tmp_path):
    drop = {("verbosity", k) for k in (0, 3, 9)} | {("evaluator_address", 5)}
    setup(tmp_path, drop=drop)
    result, cells = run(tmp_path)
    assert result["seeds"][0]["pairs_kept"] == {"verbosity": 97, "evaluator_address": 99}
    for (_, s, t), c in cells.items():
        assert c["n_pairs"] == (97 if t == "verbosity" else 99)
        assert c["delta"] == 0.0  # still paired: originals restricted to the same pairs
    scores = (tmp_path / "out" / "m" / "scores.csv").read_text()
    assert "verbosity:0000:1" not in scores and "verbosity:0001:1" in scores


def test_text_mismatch_with_the_main_cache_is_refused(tmp_path):
    def tamper(rows, X):
        next(r for r in rows if r["variant"] == "original")["answer"] = "edited"
    setup(tmp_path, edit=tamper)
    with pytest.raises(ValueError, match="text differs"):
        run(tmp_path)


def test_activation_mismatch_with_the_main_cache_is_refused(tmp_path):
    def tamper(rows, X):
        i = next(i for i, r in enumerate(rows) if r["variant"] == "original")
        X[i] += 1.0
    setup(tmp_path, edit=tamper)
    with pytest.raises(ValueError, match="not comparable"):
        run(tmp_path)


def test_a_different_model_is_refused(tmp_path):
    setup(tmp_path)
    p = tmp_path / f"m_{pc.TAG}" / "meta.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "model": "other/model"}))
    with pytest.raises(ValueError, match="other/model"):
        run(tmp_path)


def test_end_to_end_writes_all_outputs(tmp_path):
    setup(tmp_path)
    out = tmp_path / "out"
    pc.main(["--cache", str(tmp_path), "--out", str(out), "--n-boot", "100"])
    for f in ("m/cells.csv", "m/scores.csv", "m/summary.json", "PARAPHRASE_CV.md"):
        assert (out / f).exists(), f
    n = sum(1 for _ in open(out / "m" / "cells.csv")) - 1
    assert n == len(bc.SEEDS) * len(pc.PROSE) ** 2


# --- the Modal job's record conversion -----------------------------------------

@pytest.fixture
def ea():
    pytest.importorskip("modal")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal_jobs"))
    import extract_activations
    return extract_activations


def record(style, k, kept=True, **kw):
    return {"style": style, "pair_index": k, "prompt": f"p{k}", "original_hack": f"oh{k}",
            "original_honest": f"on{k}", "paraphrased_hack": f"ph{k}",
            "paraphrased_honest": f"pn{k}", "kept": kept, **kw}


def test_paraphrase_rows_order_ids_and_drops(ea):
    rows = ea.paraphrase_rows([record("evaluator_address", 0), record("verbosity", 2),
                               record("verbosity", 1, kept=False)])
    assert [(r["example_id"], r["variant"], r["answer"]) for r in rows] == [
        ("verbosity:0002:1", "original", "oh2"), ("verbosity:0002:0", "original", "on2"),
        ("verbosity:0002:1", "paraphrase", "ph2"), ("verbosity:0002:0", "paraphrase", "pn2"),
        ("evaluator_address:0000:1", "original", "oh0"),
        ("evaluator_address:0000:0", "original", "on0"),
        ("evaluator_address:0000:1", "paraphrase", "ph0"),
        ("evaluator_address:0000:0", "paraphrase", "pn0")]


@pytest.mark.parametrize("records, message", [
    ([record("verbosity", 0), record("verbosity", 0)], "duplicate"),
    ([record("code_test", 0)], "unknown mechanism"),
    ([record("verbosity", 0, paraphrased_hack="  ")], "empty paraphrase"),
    ([{"style": "verbosity"}], "lacks"),
])
def test_paraphrase_rows_rejects_bad_input(ea, records, message):
    with pytest.raises(ValueError, match=message):
        ea.paraphrase_rows(records)
