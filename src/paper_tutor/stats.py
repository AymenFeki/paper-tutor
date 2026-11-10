"""Statistics for the evaluation report: intervals, paired tests, power and rater agreement.

Everything here works on plain per-query numbers (hits as 0/1, reciprocal ranks, labels), so
it can be tested without a database or a model. Functions that draw random numbers take a
seed and return the same result for the same seed.
"""

from collections.abc import Hashable, Sequence

import numpy as np
from scipy.stats import binom


def bootstrap_mean_ci(
    values: Sequence[float],
    strata: Sequence[Hashable] | None = None,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-query values.

    Resamples the queries with replacement and takes the mean each time; the interval is the
    middle `level` share of those means. With strata (one label per value, e.g. the research
    area), queries are resampled inside each stratum, so every resample has the same number
    of queries per area as the test set, which is how the set was built.

    For a paired comparison pass the per-query differences (system A minus system B on the
    same query): resampling the differences keeps each pair together.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(values))]
    if strata is not None:
        labels = np.asarray(strata)
        groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    # one row per resample; each stratum contributes the sum of its own resampled values
    totals = np.zeros(n_resamples)
    for group in groups:
        picks = rng.choice(values[group], size=(n_resamples, len(group)), replace=True)
        totals += picks.sum(axis=1)
    means = totals / len(values)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def _mcnemar_p(k: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Two-sided exact p-value when k of d discordant queries favour one system (fair-coin null)."""
    return np.minimum(1.0, 2 * binom.cdf(np.minimum(k, d - k), d, 0.5))


def mcnemar_exact(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> dict:
    """Exact McNemar test for two systems run on the same queries.

    Only the discordant queries carry information: those that one system gets right and the
    other wrong. If the systems were equally good, each discordant query would favour either
    one with probability 1/2, so the count is tested against Binomial(discordant, 1/2).
    Returns the two discordant counts and the two-sided p-value (1.0 if there are none).
    """
    a, b = np.asarray(hits_a, dtype=bool), np.asarray(hits_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("both systems need one result per query, in the same order")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p_value = float(_mcnemar_p(np.array(only_a), np.array(only_a + only_b)))
    return {"only_a": only_a, "only_b": only_b, "p_value": p_value}


def mcnemar_power(n: int, p_only_a: float, p_only_b: float, alpha: float = 0.05) -> float:
    """Probability that the exact McNemar test rejects at level alpha with n queries.

    p_only_a and p_only_b are the assumed shares of queries that only system A, or only
    system B, gets right. Computed exactly, without simulation: the number of discordant
    queries is Binomial(n, p_only_a + p_only_b), and given d of them the number favouring A
    is Binomial(d, p_only_a / (p_only_a + p_only_b)).
    """
    p_discordant = p_only_a + p_only_b
    if p_discordant == 0:
        return 0.0
    power = 0.0
    for d in range(1, n + 1):
        k = np.arange(d + 1)
        rejected = _mcnemar_p(k, np.full(d + 1, d)) < alpha
        p_reject = binom.pmf(k, d, p_only_a / p_discordant)[rejected].sum()
        power += binom.pmf(d, n, p_discordant) * p_reject
    return float(power)


def cohen_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Cohen's kappa: agreement between two raters beyond what chance alone would give.

    kappa = (observed agreement - chance agreement) / (1 - chance agreement), where chance
    agreement is what two raters with these label frequencies would reach by labelling
    independently. 1 = perfect, 0 = no better than chance. NaN if both raters use a single,
    identical label throughout (chance agreement is then 1 and kappa is undefined).
    """
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("both raters need one label per item, and at least one item")
    observed = float(np.mean(a == b))
    chance = float(sum(np.mean(a == label) * np.mean(b == label) for label in np.union1d(a, b)))
    if chance == 1:
        return float("nan")
    return (observed - chance) / (1 - chance)


def kappa_ci(
    labels_a: Sequence[Hashable],
    labels_b: Sequence[Hashable],
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for Cohen's kappa: resample the items, recompute kappa.

    Resamples where kappa is undefined (everything in one class) are left out.
    """
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), size=(n_resamples, len(a)))
    kappas = np.array([cohen_kappa(a[rows], b[rows]) for rows in picks])
    tail = (1 - level) / 2
    low, high = np.nanquantile(kappas, [tail, 1 - tail])
    return float(low), float(high)
