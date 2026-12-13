"""Paired flip counts and an exact McNemar test for two releases on the same cases.

A negative flip is a case the baseline classified correctly and the candidate does
not; a positive flip is the reverse. The negative flip rate (NFR) follows Yan et al.,
"Positive-Congruent Training", CVPR 2021 (arXiv:2011.09161) and Xie et al.,
"Regression Bugs Are In Your Model!", ACL 2021 (arXiv:2105.03048). Changes between
two incorrect labels are neither flip and do not enter the McNemar test.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import comb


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
    }
