"""prediction-diff discover: groups of similar inputs, built without looking at outcomes."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from prediction_diff.discover import (
    discover_regressed_groups,
    embedding_groups,
    main,
    parse_embeddings,
    parse_texts,
    text_embeddings,
)


def _clustered(seed=0, clusters=6, per=60, dims=16):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((clusters, dims)) * 4
    points, owner = [], []
    for c in range(clusters):
        points.append(centres[c] + rng.standard_normal((per, dims)))
        owner += [c] * per
    return np.vstack(points), owner


def _releases(owner, bad_cluster, rate, seed=0):
    rng = random.Random(seed)
    expected, base, cand = {}, {}, {}
    for i, c in enumerate(owner):
        key = f"case-{i:04d}"
        expected[key] = base[key] = cand[key] = f"label-{c}"
        if rng.random() < 0.03:  # background churn in both directions
            if rng.random() < 0.5:
                cand[key] = "other"
            else:
                base[key] = "other"
        if c == bad_cluster and base[key] == expected[key] and rng.random() < rate:
            cand[key] = "other"
    return expected, base, cand


def test_finds_planted_group_and_names_its_label():
    points, owner = _clustered()
    expected, base, cand = _releases(owner, bad_cluster=2, rate=0.5)
    embeddings = {f"case-{i:04d}": row.tolist() for i, row in enumerate(points)}
    result = discover_regressed_groups(expected, base, cand, embeddings)
    assert result["regressed_groups"], "the planted regression should be found"
    top = result["regressed_groups"][0]
    assert top["common_expected_labels"][0]["label"] == "label-2"
    assert top["accuracy_change"] < 0
    assert top["accuracy_change_interval"][1] < 0
    planted = {k for k, c in zip(sorted(expected), owner, strict=True) if c == 2}
    assert len(set(top["negative_flip_ids"]) & planted) >= 0.5 * len(top["negative_flip_ids"])


def test_no_group_when_nothing_got_worse():
    points, owner = _clustered(seed=3)
    false_runs = 0
    for seed in range(10):
        expected, base, cand = _releases(owner, bad_cluster=None, rate=0.0, seed=seed)
        embeddings = {f"case-{i:04d}": row.tolist() for i, row in enumerate(points)}
        result = discover_regressed_groups(expected, base, cand, embeddings)
        false_runs += bool(result["regressed_groups"])
    assert false_runs <= 2


def test_groups_do_not_depend_on_outcomes():
    points, _ = _clustered()
    unit = points / np.linalg.norm(points, axis=1, keepdims=True)
    first = embedding_groups(unit, min_size=15)
    second = embedding_groups(unit, min_size=15)
    assert [m for _, m in first] == [m for _, m in second]
    assert all(len(m) >= 15 for _, m in first)


def test_text_embedding_is_deterministic_and_unit_length():
    texts = [
        "my card was declined",
        "card declined at the shop",
        "how do I top up",
        "top up failed",
        "where is my refund",
        "refund still missing",
    ] * 4
    a, b = text_embeddings(texts, dims=8), text_embeddings(texts, dims=8)
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    # Similar messages are closer than unrelated ones.
    assert a[0] @ a[1] > a[0] @ a[2]


def test_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        discover_regressed_groups({"a": "x"}, {"a": "x"}, {"b": "x"}, {"a": [1.0]})
    with pytest.raises(ValueError):
        discover_regressed_groups({"a": "x"}, {"a": "x"}, {"a": "x"}, {"b": [1.0]})
    with pytest.raises(ValueError):
        discover_regressed_groups({"a": "x"}, {"a": "x"}, {"a": "x"})


def test_parsers():
    assert parse_texts(b"case_id,text\na,hello\n", "t.csv") == {"a": "hello"}
    assert parse_texts(json.dumps({"a": {"text": "hi"}}).encode(), "t.json") == {"a": "hi"}
    assert parse_embeddings(b"case_id,x,y\na,1,2\n") == {"a": [1.0, 2.0]}
    with pytest.raises(ValueError):
        parse_embeddings(b"id,x\na,1\n")


def test_cli_on_banking77_texts(tmp_path, capsys):
    root = "examples/deployment_comparison/"
    code = main(
        [
            root + "policy.json",
            root + "predictions.csv",
            "--texts",
            root + "case_inputs.json",
            "--json",
            str(tmp_path / "groups.json"),
        ]
    )
    assert code == 0
    result = json.loads((tmp_path / "groups.json").read_text())
    # Only 8 answers changed in the quantization comparison: nothing is shown worse.
    assert result["regressed_groups"] == []
    assert result["groups_enumerated"] > 1000
    assert "No group of similar inputs" in capsys.readouterr().out
