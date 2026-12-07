import numpy as np
import pytest

from sparse_ranking import estimators as est
from sparse_ranking import metrics as m


def test_wilson_penalises_small_samples():
    # 2/2 positive must rank below 900/1000 positive.
    scores = est.wilson_lower_bound([2, 900], [2, 1000])
    assert scores[0] < scores[1]


def test_wilson_converges_to_raw_mean():
    score = est.wilson_lower_bound([80_000], [100_000])[0]
    assert score == pytest.approx(0.8, abs=0.005)


def test_wilson_handles_zero_ratings():
    assert est.wilson_lower_bound([0], [0])[0] == 0.0


def test_bayesian_mean_shrinks_towards_prior():
    alpha, beta = 5.0, 5.0  # prior mean 0.5
    small, large = est.bayesian_mean([1, 100], [1, 100], alpha, beta)
    assert 0.5 < small < large < 1.0


def test_fit_beta_prior_recovers_mean():
    rng = np.random.default_rng(0)
    quality = rng.beta(6, 4, size=5000)
    totals = rng.integers(20, 200, size=5000)
    positives = rng.binomial(totals, quality)
    alpha, beta = est.fit_beta_prior(positives, totals)
    assert alpha / (alpha + beta) == pytest.approx(0.6, abs=0.01)
    assert alpha + beta == pytest.approx(10, rel=0.25)


def test_ndcg_is_one_for_perfect_order():
    relevance = np.array([0.9, 0.1, 0.5])
    assert m.ndcg_at_k(relevance, relevance, 3) == pytest.approx(1.0)


def test_precision_at_k():
    relevance = np.arange(10) / 10  # best 20% = items 8 and 9
    scores = relevance.copy()
    assert m.precision_at_k(scores, relevance, 2) == 1.0
    assert m.precision_at_k(-scores, relevance, 2) == 0.0
