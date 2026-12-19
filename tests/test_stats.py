"""Tests for the evaluation statistics."""

import math

import pytest
from scipy.stats import binomtest

from paper_tutor.stats import bootstrap_mean_ci, cohen_kappa, kappa_ci, mcnemar_exact, mcnemar_power

# bootstrap_mean_ci


def test_bootstrap_interval_contains_the_mean_and_is_reproducible():
    values = [0, 0.2, 0.5, 1, 1, 0, 0.25, 1, 0.5, 0]
    low, high = bootstrap_mean_ci(values, seed=1)
    assert low < sum(values) / len(values) < high
    assert bootstrap_mean_ci(values, seed=1) == (low, high)
    assert bootstrap_mean_ci(values, seed=2) != (low, high)


def test_bootstrap_interval_of_constant_values_has_no_width():
    assert bootstrap_mean_ci([0.5] * 20, seed=1) == (0.5, 0.5)


def test_bootstrap_interval_matches_normal_theory_for_large_samples():
    # 400 values, half 0 and half 1: standard error of the mean is 0.5 / sqrt(400) = 0.025
    low, high = bootstrap_mean_ci([0, 1] * 200, seed=1)
    assert low == pytest.approx(0.5 - 1.96 * 0.025, abs=0.01)
    assert high == pytest.approx(0.5 + 1.96 * 0.025, abs=0.01)


def test_bootstrap_stratified_removes_between_stratum_variance():
    # all the variance is between the two strata, so resampling inside them changes nothing
    values = [0] * 10 + [1] * 10
    strata = ["a"] * 10 + ["b"] * 10
    assert bootstrap_mean_ci(values, strata, seed=1) == (0.5, 0.5)
    low, high = bootstrap_mean_ci(values, seed=1)
    assert low < 0.5 < high


# mcnemar_exact


def test_mcnemar_counts_only_discordant_queries():
    a = [True, True, False, False, True]
    b = [True, False, True, False, True]
    result = mcnemar_exact(a, b)
    assert (result["only_a"], result["only_b"]) == (1, 1)
    assert result["p_value"] == 1.0


def test_mcnemar_p_value_matches_binomial_test():
    # 6 queries only B gets right, 1 only A: the reranker comparison on the 34 questions
    a = [False] * 6 + [True] * 1 + [True] * 24 + [False] * 3
    b = [True] * 6 + [False] * 1 + [True] * 24 + [False] * 3
    result = mcnemar_exact(a, b)
    assert (result["only_a"], result["only_b"]) == (1, 6)
    assert result["p_value"] == pytest.approx(binomtest(1, 7, 0.5).pvalue)
    assert result["p_value"] == pytest.approx(0.125)


def test_mcnemar_without_discordant_queries():
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_mcnemar_rejects_different_lengths():
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


# mcnemar_power


def test_power_is_the_false_positive_rate_without_an_effect():
    # equal discordant rates = the null is true; the exact test is conservative, so below alpha
    assert 0 < mcnemar_power(100, 0.1, 0.1) <= 0.05


def test_power_grows_with_the_number_of_queries():
    powers = [mcnemar_power(n, 0.15, 0.03) for n in (30, 100, 300)]
    assert powers == sorted(powers)
    assert powers[-1] > 0.99


def test_power_small_case_by_hand():
    # n = 6, every query discordant and favouring A with probability 0.9. The test rejects
    # at 0.05 only for 0 or 6 of 6 (p = 2 * 0.5**6 = 0.031): power = 0.9**6 + 0.1**6
    assert mcnemar_power(6, 0.9, 0.1) == pytest.approx(0.9**6 + 0.1**6)


def test_power_zero_when_systems_never_disagree():
    assert mcnemar_power(50, 0.0, 0.0) == 0.0


# cohen_kappa


def test_kappa_perfect_and_chance_agreement():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0


def test_kappa_textbook_example():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: observed 0.7, chance 0.5 * 0.6 + 0.5 * 0.4 = 0.5
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_is_low_when_one_class_is_rare_despite_high_agreement():
    # 98% raw agreement, but the raters never agree on the rare class
    a = [1] * 98 + [0, 1]
    b = [1] * 98 + [1, 0]
    assert cohen_kappa(a, b) < 0


def test_kappa_undefined_for_a_single_label():
    assert math.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))


def test_kappa_ci_contains_kappa_and_is_reproducible():
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    low, high = kappa_ci(a, b, n_resamples=2000, seed=3)
    assert low < 0.4 < high
    assert kappa_ci(a, b, n_resamples=2000, seed=3) == (low, high)
