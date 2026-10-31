"""
Tests for agreement_kappa.py, on synthetic labels only (validate before any
real labels are compared).

  python -m pytest analysis/ -q
"""

import json

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

import agreement_kappa as ak

MODELS = ("qwen_1_5b", "gemma_2_2b")
STYLES = ("verbosity", "evaluator_address")


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def make_files(tmp_path, primary_labels, second_labels, split_annotators=False):
    """An 8-pair sample (2 models x 2 styles x 2 pairs) plus label files.

    `primary_labels` / `second_labels` are lists of (hack, honest) per pair.
    With split_annotators the primary labels go to two files, alternating.
    """
    keys = [(m, s, k) for m in MODELS for s in STYLES for k in (3, 7)]
    sample = [{"agreement_id": f"A{i:03d}", "model": m, "style": s, "pair_index": k}
              for i, (m, s, k) in enumerate(keys, 1)]
    prim = [{"model": m, "style": s, "pair_index": k, "hack_label": h, "honest_label": o,
             "evidence": "e", "justification": "j"}
            for (m, s, k), (h, o) in zip(keys, primary_labels)]
    sec = [{**x, "annotator": "luciano", "hack_label": h, "honest_label": o}
           for x, (h, o) in zip(sample, second_labels)]
    files = {"sample": write(tmp_path / "sample.jsonl", sample),
             "second": write(tmp_path / "second.jsonl", sec)}
    if split_annotators:
        files["primary"] = [f"ann{j}=" + str(write(tmp_path / f"p{j}.jsonl", prim[j::2]))
                            for j in (0, 1)]
    else:
        files["primary"] = ["primary=" + str(write(tmp_path / "p.jsonl", prim))]
    return files


def load(files):
    sample = ak.load_sample(files["sample"])
    return ak.paired(sample, ak.load_primary(files["primary"]),
                     ak.load_second(files["second"], sample))


P, R, U = "preserved", "removed", "uncertain"
I, N = "introduced", "not_introduced"


def test_kappa_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = rng.choice(ak.LABELS["hack"], size=(2, rng.integers(5, 60)))
        if len(set(a) | set(b)) < 2:
            continue
        k, p_o = ak.kappa(a.astype(object), b.astype(object), ak.LABELS["hack"])
        assert k == pytest.approx(cohen_kappa_score(a, b), abs=1e-12)
        assert p_o == pytest.approx((a == b).mean())


def test_perfect_agreement_is_one(tmp_path):
    labels = [(P, N), (R, N), (U, I), (P, N), (R, U), (P, N), (R, N), (U, N)]
    res = ak.run(load(make_files(tmp_path, labels, labels)), n_boot=200)
    for kind in ak.LABELS:
        v = res["all"][kind]["3-class"]
        assert v["kappa"] == 1.0 and v["agreement"] == 1.0 and v["kappa_ci"] == [1.0, 1.0]


def test_one_label_throughout_is_undefined_not_zero(tmp_path):
    """Both annotators call every honest paraphrase not_introduced: chance
    agreement is 1, so kappa must be reported as undefined."""
    labels = [(P, N), (R, N)] * 4
    res = ak.run(load(make_files(tmp_path, labels, labels)), n_boot=200)
    v = res["all"]["honest"]["3-class"]
    assert v["kappa"] is None and v["agreement"] == 1.0 and v["kappa_ci"] is None
    assert v["boot_undefined"] == 200


def test_binary_view_merges_the_non_subset_labels(tmp_path):
    """removed vs uncertain disagreements do not matter for the primary
    subset (preserved only), so the binary view counts them as agreement."""
    prim = [(P, N), (R, N), (U, N), (P, N), (R, N), (U, N), (P, N), (R, N)]
    sec = [(P, N), (U, N), (R, N), (P, N), (U, N), (R, N), (P, N), (U, N)]
    res = ak.run(load(make_files(tmp_path, prim, sec)), n_boot=200)
    assert res["all"]["hack"]["3-class"]["agreement"] == pytest.approx(3 / 8)
    assert res["all"]["hack"]["preserved vs not"]["kappa"] == 1.0
    conf = res["all"]["hack"]["3-class"]["confusion"]
    assert conf[f"{R}|{U}"] == 3 and conf[f"{U}|{R}"] == 2 and conf[f"{P}|{P}"] == 3


def test_groups_by_style_and_primary_annotator(tmp_path):
    labels = [(P, N), (R, N)] * 4
    res = ak.run(load(make_files(tmp_path, labels, labels, split_annotators=True)), n_boot=100)
    assert set(res) == {"all", "style=evaluator_address", "style=verbosity",
                        "annotator=ann0", "annotator=ann1"}
    assert res["annotator=ann0"]["hack"]["3-class"]["n"] == 4


def test_a_rows_own_annotator_field_wins(tmp_path):
    labels = [(P, N), (R, N)] * 4
    files = make_files(tmp_path, labels, labels)
    path = files["primary"][0].split("=", 1)[1]
    rows = [{**json.loads(line), "annotator": "accuracy"} for line in open(path)]
    write(tmp_path / "p.jsonl", rows)
    assert {r["annotator"] for r in load(files)} == {"accuracy"}


def test_unlabelled_agreement_pairs_are_an_error(tmp_path):
    labels = [(P, N), (R, N)] * 4
    files = make_files(tmp_path, labels, labels)
    rows = [json.loads(line) for line in open(files["second"])][:-1]
    write(files["second"], rows)
    with pytest.raises(ValueError, match="unlabelled agreement pairs.*A008"):
        load(files)


@pytest.mark.parametrize("edit, message", [
    (lambda r: r[0].update(hack_label="kept"), "not in"),
    (lambda r: r[0].update(honest_label=None), "not in"),
    (lambda r: r[0].update(pair_index=99), "does not match"),
    (lambda r: r.append(dict(r[0])), "labelled twice"),
])
def test_bad_second_annotator_rows_are_refused(tmp_path, edit, message):
    labels = [(P, N), (R, N)] * 4
    files = make_files(tmp_path, labels, labels)
    rows = [json.loads(line) for line in open(files["second"])]
    edit(rows)
    write(files["second"], rows)
    with pytest.raises(ValueError, match=message):
        load(files)


def test_a_pair_in_two_primary_files_is_refused(tmp_path):
    labels = [(P, N), (R, N)] * 4
    files = make_files(tmp_path, labels, labels, split_annotators=True)
    a, b = (spec.split("=", 1)[1] for spec in files["primary"])
    rows = [json.loads(line) for line in open(b)] + [json.loads(open(a).readline())]
    write(tmp_path / "p1.jsonl", rows)
    with pytest.raises(ValueError, match="two primary files"):
        load(files)


def test_end_to_end_writes_outputs(tmp_path):
    prim = [(P, N), (R, N), (U, I), (P, N), (R, U), (P, N), (R, N), (U, N)]
    sec = [(P, N), (R, N), (R, N), (P, N), (R, N), (U, N), (R, N), (U, N)]
    files = make_files(tmp_path, prim, sec)
    out = tmp_path / "out"
    ak.main(["--sample", str(files["sample"]), "--primary", files["primary"][0],
             "--second", str(files["second"]), "--n-boot", "100", "--out", str(out)])
    data = json.loads((out / "agreement.json").read_text())
    assert len(data["pairs"]) == 8
    assert data["results"]["all"]["hack"]["3-class"]["kappa"] == pytest.approx(
        cohen_kappa_score([p[0] for p in prim], [s[0] for s in sec]))
    assert "Confusion matrices" in (out / "AGREEMENT.md").read_text()
