import random
from math import log, sqrt

import pytest

from prediction_diff.flip_metrics import (
    clopper_pearson,
    compatibility_metrics,
    flip_metrics,
    mcnemar_exact_p,
    paired_difference_interval,
)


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
        "accuracy_change": 0.0,
        "accuracy_change_interval": list(paired_difference_interval(3, 3, 10)),
        # Baseline right on c0-c2, c8, c9; only c8 and c9 stay right.
        "backward_trust_compatibility": 0.4,
        # Candidate wrong on c0-c2, c6, c7; only c6 and c7 were already wrong.
        "backward_error_compatibility": 0.4,
        "negative_flips_by_expected_label": {"y": 3},
        "negative_flip_transitions": [{"expected": "y", "candidate": "n", "count": 3}],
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


@pytest.mark.parametrize(
    ("negative", "positive", "count", "confidence", "lower", "upper"),
    [
        # Tango (Statistics in Medicine 1998), Table VII: b = 9, c = 3, n = 32 gives the
        # score interval -0.027 to 0.390 for the difference in the direction of b.
        (3, 9, 32, 0.95, -0.027, 0.390),
        # Tango Table I, 90% intervals with b = 0.
        (0, 0, 30, 0.90, -0.083, 0.083),
        (0, 1, 30, 0.90, -0.052, 0.136),
        (0, 2, 30, 0.90, -0.022, 0.183),
        (0, 0, 50, 0.90, -0.051, 0.051),
        (0, 1, 50, 0.90, -0.032, 0.085),
        (0, 2, 50, 0.90, -0.013, 0.114),
        (0, 1, 80, 0.90, -0.021, 0.054),
        (0, 2, 80, 0.90, -0.009, 0.073),
    ],
)
def test_paired_difference_matches_published_tango_intervals(
    negative, positive, count, confidence, lower, upper
):
    low, high = paired_difference_interval(negative, positive, count, confidence)
    assert low == pytest.approx(lower, abs=6e-4)
    assert high == pytest.approx(upper, abs=6e-4)
    # Swapping the roles of the releases mirrors the interval.
    mirror = paired_difference_interval(positive, negative, count, confidence)
    assert mirror == pytest.approx((-high, -low), abs=1e-12)


def _brute_force_score(negative, positive, count, delta):
    """Score statistic with the restricted MLE found by direct likelihood search."""
    concordant = count - negative - positive

    def loglik(p):
        q = p + delta
        rest = 1 - p - q
        terms = [(negative, p), (positive, q), (concordant, rest)]
        if any(prob <= 0 and n > 0 for n, prob in terms) or rest < 0:
            return float("-inf")
        return sum(n * log(prob) for n, prob in terms if n > 0)

    low, high = max(0.0, -delta), (1 - delta) / 2
    for _ in range(200):  # Ternary search: the log-likelihood is concave in p.
        a, b = low + (high - low) / 3, high - (high - low) / 3
        if loglik(a) < loglik(b):
            low = a
        else:
            high = b
    p = (low + high) / 2
    variance = count * (2 * p + delta * (1 - delta))
    return (positive - negative - count * delta) / sqrt(variance)


@pytest.mark.parametrize(
    ("negative", "positive", "count"), [(3, 9, 32), (0, 1, 30), (7, 2, 500), (40, 55, 1969)]
)
def test_paired_difference_bounds_solve_the_brute_force_score_equation(negative, positive, count):
    low, high = paired_difference_interval(negative, positive, count)
    assert _brute_force_score(negative, positive, count, low) == pytest.approx(1.959964, abs=1e-4)
    assert _brute_force_score(negative, positive, count, high) == pytest.approx(-1.959964, abs=1e-4)


def test_paired_difference_coverage_is_near_nominal_by_simulation():
    # Fixed seed: 2,000 simulated evaluations of 300 cases with 2% negative and 3%
    # positive flip probabilities; the true difference is +1 point.
    generator = random.Random(20261213)
    hits = 0
    for _ in range(2000):
        draws = [generator.random() for _ in range(300)]
        negative = sum(value < 0.02 for value in draws)
        positive = sum(0.02 <= value < 0.05 for value in draws)
        low, high = paired_difference_interval(negative, positive, 300)
        hits += low <= 0.01 <= high
    assert 0.93 <= hits / 2000 <= 0.98


def test_paired_difference_rejects_invalid_input():
    for args in ((1, 1, 1), (-1, 0, 5), (0, 0, 0)):
        with pytest.raises(ValueError):
            paired_difference_interval(*args)
    with pytest.raises(ValueError):
        paired_difference_interval(0, 0, 5, confidence=0.0)


def test_compatibility_is_undefined_without_a_denominator():
    expected = {"a": "x", "b": "y"}
    result = compatibility_metrics(expected, {"a": "z", "b": "z"}, dict(expected))
    assert result["backward_trust_compatibility"] is None
    assert result["backward_error_compatibility"] is None
    assert result["negative_flip_transitions"] == []
