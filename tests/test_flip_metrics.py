import pytest

from model_forensics.flip_metrics import clopper_pearson, flip_metrics, mcnemar_exact_p


@pytest.mark.parametrize(
    ("negative", "positive", "expected"),
    [
        # Equal discordant counts: doubled tail exceeds 1 and is capped.
        (3, 3, 1.0),
        # No discordant pairs: no evidence of a difference.
        (0, 0, 1.0),
        # One discordant pair: 2 * 0.5 = 1.
        (1, 0, 1.0),
        # 0 vs 5: 2 * (1/32) = 1/16.
        (0, 5, 0.0625),
        # 1 vs 9: 2 * (1 + 10) / 1024 = 22/1024.
        (1, 9, 22 / 1024),
        (9, 1, 22 / 1024),
        # 2 vs 8: 2 * (1 + 10 + 45) / 1024 = 112/1024.
        (2, 8, 112 / 1024),
    ],
)
def test_mcnemar_exact_hand_checked(negative, positive, expected):
    assert mcnemar_exact_p(negative, positive) == pytest.approx(expected, rel=1e-12)


def test_mcnemar_exact_large_counts_stay_finite():
    # Integer arithmetic avoids overflow; 2 / 2**2000 underflows towards zero.
    assert 0.0 <= mcnemar_exact_p(0, 2000) < 1e-300
    assert mcnemar_exact_p(0, 50) == 2.0**-49
    assert mcnemar_exact_p(1000, 1000) == 1.0


def test_mcnemar_rejects_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 2)


def test_flip_metrics_counts_each_case_once():
    expected = {f"c{i}": "y" for i in range(10)}
    baseline = dict(expected)
    candidate = dict(expected)
    # Three negative flips, three positive flips, two wrong-to-wrong changes.
    for key in ("c0", "c1", "c2"):
        candidate[key] = "n"
    for key in ("c3", "c4", "c5"):
        baseline[key] = "n"
    baseline["c6"], candidate["c6"] = "a", "b"
    baseline["c7"], candidate["c7"] = "b", "a"
    result = flip_metrics(expected, baseline, candidate)
    assert result == {
        "case_count": 10,
        "negative_flips": 3,
        "positive_flips": 3,
        "negative_flip_rate": 0.3,
        "positive_flip_rate": 0.3,
        "mcnemar_exact_p": 1.0,
        "confidence_level": 0.95,
        "negative_flip_rate_interval": list(clopper_pearson(3, 10)),
        "positive_flip_rate_interval": list(clopper_pearson(3, 10)),
    }


def test_flip_metrics_identical_releases_have_no_discordant_cases():
    expected = {"a": "x", "b": "y"}
    predictions = {"a": "x", "b": "z"}
    result = flip_metrics(expected, predictions, dict(predictions))
    assert result["negative_flips"] == result["positive_flips"] == 0
    assert result["negative_flip_rate"] == result["positive_flip_rate"] == 0.0
    assert result["mcnemar_exact_p"] == 1.0


def test_flip_metrics_rejects_mismatched_cases():
    with pytest.raises(ValueError):
        flip_metrics({"a": "x"}, {"a": "x"}, {"b": "x"})
    with pytest.raises(ValueError):
        flip_metrics({}, {}, {})


@pytest.mark.parametrize(
    ("successes", "trials", "lower", "upper"),
    [
        # Reference values from scipy.stats.beta quantiles (Clopper-Pearson).
        (0, 10, 0.0, 0.30849710781876083),
        (10, 10, 0.6915028921812392, 1.0),
        (5, 10, 0.18708602844739955, 0.8129139715526005),
        (3, 1969, 0.0003143165395493092, 0.004446135827331259),
        (1, 2, 0.01257911709342505, 0.9874208829065749),
    ],
)
def test_clopper_pearson_matches_beta_quantiles(successes, trials, lower, upper):
    low, high = clopper_pearson(successes, trials)
    assert low == pytest.approx(lower, abs=1e-12)
    assert high == pytest.approx(upper, abs=1e-12)


def test_clopper_pearson_contains_estimate_and_narrows_with_more_cases():
    small = clopper_pearson(3, 100)
    large = clopper_pearson(300, 10_000)
    assert small[0] < 0.03 < small[1]
    assert large[0] < 0.03 < large[1]
    assert large[1] - large[0] < small[1] - small[0]


def test_clopper_pearson_rejects_invalid_input():
    for args in ((1, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError):
            clopper_pearson(*args)
    with pytest.raises(ValueError):
        clopper_pearson(1, 5, confidence=1.0)


def test_flip_metrics_reports_exact_intervals():
    expected = {f"c{i}": "y" for i in range(10)}
    candidate = dict(expected, c0="n")
    result = flip_metrics(expected, dict(expected), candidate)
    assert result["confidence_level"] == 0.95
    assert result["negative_flip_rate_interval"] == list(clopper_pearson(1, 10))
    assert result["positive_flip_rate_interval"] == [0.0, pytest.approx(0.30849710781876083)]
