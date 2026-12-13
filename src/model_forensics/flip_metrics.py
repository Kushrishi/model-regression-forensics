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

from collections.abc import Mapping
from math import comb, exp, lgamma, log, log1p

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
    }
