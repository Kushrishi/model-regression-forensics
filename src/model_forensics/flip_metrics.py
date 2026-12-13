"""Paired flip counts and an exact McNemar test for two releases on the same cases.

A negative flip is a case the baseline classified correctly and the candidate does
not; a positive flip is the reverse. The negative flip rate (NFR) follows Yan et al.,
"Positive-Congruent Training", CVPR 2021 (arXiv:2011.09161) and Xie et al.,
"Regression Bugs Are In Your Model!", ACL 2021 (arXiv:2105.03048). Changes between
two incorrect labels are neither flip and do not enter the McNemar test.

Flip rates also carry exact (Clopper-Pearson) two-sided 95% intervals, so a small
observed rate on few cases is reported together with the rates the data cannot rule
out. The interval treats cases as independent draws; it does not account for
duplicated or correlated cases in the evaluation set.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from math import comb, exp, lgamma, log, log1p, sqrt
from statistics import NormalDist

CONFIDENCE_LEVEL = 0.95


def mcnemar_exact_p(negative: int, positive: int) -> float:
    """Two-sided exact McNemar p-value: a binomial test with p = 0.5 on discordant pairs.

    The two-sided value doubles the smaller tail and is capped at 1.0. With no
    discordant pairs there is no evidence of a difference, so the value is 1.0.
    """
    if negative < 0 or positive < 0:
        raise ValueError("flip counts must be non-negative")
    trials = negative + positive
    if trials == 0:
        return 1.0
    tail = sum(comb(trials, k) for k in range(min(negative, positive) + 1))
    # Exact integer arithmetic until the final division.
    return min(1.0, 2 * tail / 2**trials)


def _log_pmf(k: int, trials: int, log_p: float, log_q: float) -> float:
    return (
        lgamma(trials + 1)
        - lgamma(k + 1)
        - lgamma(trials - k + 1)
        + k * log_p
        + (trials - k) * log_q
    )


def _tail_sum(start: int, stop: int, step: int, trials: int, log_p: float, log_q: float) -> float:
    """Sum pmf terms moving away from the mode; they shrink, so stop once negligible."""
    total = 0.0
    for k in range(start, stop, step):
        term = exp(_log_pmf(k, trials, log_p, log_q))
        total += term
        if term < 1e-18 * total:
            break
    return total


def _binomial_cdf(successes: int, trials: int, probability: float) -> float:
    """P(X <= successes) for X ~ Binomial(trials, probability)."""
    if probability <= 0.0 or successes >= trials:
        return 1.0
    if probability >= 1.0 or successes < 0:
        return 0.0
    log_p, log_q = log(probability), log1p(-probability)
    if successes < trials * probability:
        # Lower tail below the mean: terms decrease from `successes` down to 0.
        return min(1.0, _tail_sum(successes, -1, -1, trials, log_p, log_q))
    # Otherwise sum the upper tail above `successes`, whose terms decrease upward.
    return max(0.0, 1.0 - _tail_sum(successes + 1, trials + 1, 1, trials, log_p, log_q))


def clopper_pearson(
    successes: int, trials: int, confidence: float = CONFIDENCE_LEVEL
) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for a binomial proportion.

    The bounds solve P(X >= k | lower) = alpha/2 and P(X <= k | upper) = alpha/2 by
    bisection on the exact binomial distribution, so no SciPy dependency is needed.
    The bounds are 0 when no successes occur and 1 when every trial succeeds.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    tail = (1.0 - confidence) / 2.0

    def upper_bound(count: int) -> float:
        # P(X <= count | p) decreases in p; bisect for the p where it equals `tail`.
        if count == trials:
            return 1.0
        low, high = 0.0, 1.0
        for _ in range(100):
            middle = (low + high) / 2.0
            if _binomial_cdf(count, trials, middle) > tail:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    # By symmetry, the lower bound for k successes is 1 - upper bound for n - k.
    return 1.0 - upper_bound(trials - successes), upper_bound(successes)


def _tango_statistic(negative: int, positive: int, count: int, delta: float) -> float:
    """Tango's score statistic for H0: candidate minus baseline accuracy equals delta.

    The accuracy difference is (positive - negative) / count. Under H0 the restricted
    maximum-likelihood estimate of the negative-flip probability is the larger root of
    2n p^2 - (b + c - delta (2n + b - c)) p - b delta (1 - delta) = 0, with b negative
    and c positive flips (Tango, Statistics in Medicine 17:891-908, 1998, eqs. 24-26).
    """
    numerator = positive - negative - count * delta
    linear = -(negative + positive) + delta * (2 * count + negative - positive)
    constant = -negative * delta * (1.0 - delta)
    discriminant = max(0.0, linear * linear - 8.0 * count * constant)
    restricted = (sqrt(discriminant) - linear) / (4.0 * count)
    variance = count * (2.0 * restricted + delta * (1.0 - delta))
    if numerator == 0:
        return 0.0
    if variance <= 0.0:
        return float("inf") if numerator > 0 else float("-inf")
    return numerator / sqrt(variance)


def paired_difference_interval(
    negative: int, positive: int, count: int, confidence: float = CONFIDENCE_LEVEL
) -> tuple[float, float]:
    """Tango asymptotic score interval for a paired accuracy difference.

    The difference is candidate accuracy minus baseline accuracy on the same cases,
    (positive - negative) / count. Fagerland, Lydersen and Laake (Statistics in
    Medicine 33:2850-2875, 2014) recommend this interval for paired proportions; it
    stays inside [-1, 1] and has non-zero width when no case flips. Cases are treated
    as independent draws.
    """
    if count <= 0 or negative < 0 or positive < 0 or negative + positive > count:
        raise ValueError("need non-negative flip counts that sum to at most count > 0")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    critical = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    estimate = (positive - negative) / count

    def bound(target: float, low: float, high: float) -> float:
        # The statistic decreases in delta; bisect for the crossing of `target`.
        for _ in range(100):
            middle = (low + high) / 2.0
            if _tango_statistic(negative, positive, count, middle) > target:
                low = middle
            else:
                high = middle
        return (low + high) / 2.0

    return bound(critical, -1.0, estimate), bound(-critical, estimate, 1.0)


def compatibility_metrics(
    expected: Mapping[str, str], baseline: Mapping[str, str], candidate: Mapping[str, str]
) -> dict:
    """Backward compatibility scores and where new errors went.

    Backward trust compatibility (BTC) is the share of baseline-correct cases the
    candidate still gets right; backward error compatibility (BEC) is the share of
    candidate errors the baseline also made (Bansal et al., AAAI 2019; Srivastava,
    Nushi, Kamar, Shah and Horvitz, KDD 2020). Either is None when its denominator is
    empty. Transitions count (expected, baseline, candidate) labels for new errors.
    """
    baseline_correct = [key for key, label in expected.items() if baseline[key] == label]
    candidate_errors = [key for key, label in expected.items() if candidate[key] != label]
    kept = sum(candidate[key] == expected[key] for key in baseline_correct)
    old_errors = sum(baseline[key] != expected[key] for key in candidate_errors)
    transitions = Counter(
        (expected[key], candidate[key])
        for key in baseline_correct
        if candidate[key] != expected[key]
    )
    by_label = Counter(expected[key] for key in baseline_correct if candidate[key] != expected[key])
    return {
        "backward_trust_compatibility": kept / len(baseline_correct) if baseline_correct else None,
        "backward_error_compatibility": (
            old_errors / len(candidate_errors) if candidate_errors else None
        ),
        "negative_flips_by_expected_label": dict(sorted(by_label.items())),
        "negative_flip_transitions": [
            {"expected": label, "candidate": observed, "count": number}
            for (label, observed), number in sorted(
                transitions.items(), key=lambda item: (-item[1], item[0])
            )
        ],
    }


def flip_metrics(
    expected: Mapping[str, str], baseline: Mapping[str, str], candidate: Mapping[str, str]
) -> dict:
    """Count each supplied case once; slices are not pooled."""
    if not expected or set(baseline) != set(expected) or set(candidate) != set(expected):
        raise ValueError("both releases must predict exactly the evaluation cases")
    negative = sum(
        baseline[key] == label and candidate[key] != label for key, label in expected.items()
    )
    positive = sum(
        baseline[key] != label and candidate[key] == label for key, label in expected.items()
    )
    count = len(expected)
    return {
        "case_count": count,
        "negative_flips": negative,
        "positive_flips": positive,
        "negative_flip_rate": negative / count,
        "positive_flip_rate": positive / count,
        "mcnemar_exact_p": mcnemar_exact_p(negative, positive),
        "confidence_level": CONFIDENCE_LEVEL,
        "negative_flip_rate_interval": list(clopper_pearson(negative, count)),
        "positive_flip_rate_interval": list(clopper_pearson(positive, count)),
        "accuracy_change": (positive - negative) / count,
        "accuracy_change_interval": list(paired_difference_interval(negative, positive, count)),
        **compatibility_metrics(expected, baseline, candidate),
    }


def reference_comparison(
    expected: Mapping[str, str],
    baseline: Mapping[str, str],
    candidate: Mapping[str, str],
    reference: Mapping[str, str],
) -> dict:
    """Compare the candidate's negative flips with those of a run-to-run reference.

    The reference is a release that should match the baseline, such as the baseline
    retrained with another random seed or re-run on other hardware. Its negative flips
    against the baseline estimate how many flips arise without the intended change.
    The excess is candidate NFR minus reference NFR on the same cases, a paired
    difference with a Tango score interval. One reference run is one draw of that
    randomness, so the interval covers case sampling, not variation across seeds.
    Disagreement (churn) is the share of cases where two releases predict different
    labels, right or wrong (Bhojanapalli et al., arXiv:2102.03349, 2021).
    """
    if not set(expected) == set(baseline) == set(candidate) == set(reference):
        raise ValueError("all releases must predict exactly the evaluation cases")
    count = len(expected)

    def flipped(release: Mapping[str, str], key: str) -> bool:
        return baseline[key] == expected[key] and release[key] != expected[key]

    reference_flips = sum(flipped(reference, key) for key in expected)
    candidate_flips = sum(flipped(candidate, key) for key in expected)
    only_candidate = sum(flipped(candidate, k) and not flipped(reference, k) for k in expected)
    only_reference = sum(flipped(reference, k) and not flipped(candidate, k) for k in expected)
    low, high = paired_difference_interval(only_reference, only_candidate, count)
    return {
        "case_count": count,
        "reference_negative_flips": reference_flips,
        "reference_negative_flip_rate": reference_flips / count,
        "reference_negative_flip_rate_interval": list(clopper_pearson(reference_flips, count)),
        "negative_flips_in_both": candidate_flips - only_candidate,
        "negative_flip_excess": (candidate_flips - reference_flips) / count,
        "negative_flip_excess_interval": [low, high],
        "confidence_level": CONFIDENCE_LEVEL,
        "assessment": (
            "above_reference"
            if low > 0
            else "below_reference"
            if high < 0
            else "not_distinguishable"
        ),
        "candidate_disagreement_rate": sum(candidate[k] != baseline[k] for k in expected) / count,
        "reference_disagreement_rate": sum(reference[k] != baseline[k] for k in expected) / count,
    }
