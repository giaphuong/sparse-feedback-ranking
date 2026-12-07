"""Item-quality estimators that rank items from sparse binary feedback.

Every estimator takes two arrays of the same length:
    positives: number of positive ratings per item (e.g. rating >= 4)
    totals:    number of ratings per item
and returns one score per item. A higher score means a higher rank.
"""

import numpy as np
from scipy import stats


def raw_mean(positives, totals):
    """Share of positive ratings. Unstable when an item has few ratings."""
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    return np.divide(positives, totals, out=np.zeros_like(positives), where=totals > 0)


def wilson_lower_bound(positives, totals, confidence=0.95):
    """Lower bound of the Wilson score interval for a binomial proportion.

    Penalises items with few ratings: a 2/2 item scores below a 900/1000 item.
    """
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    n = np.where(totals > 0, totals, 1.0)
    p_hat = positives / n
    centre = p_hat + z**2 / (2 * n)
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)
    score = (centre - margin) / (1 + z**2 / n)
    return np.where(totals > 0, score, 0.0)


def fit_beta_prior(positives, totals, min_total=20):
    """Fit a Beta(alpha, beta) prior over item quality by the method of moments.

    Only items with at least `min_total` ratings are used, so the variance of
    the observed rates is not dominated by sampling noise.
    """
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    keep = totals >= min_total
    if keep.sum() < 2:
        raise ValueError("Not enough items with min_total ratings to fit a prior.")
    rates = positives[keep] / totals[keep]
    mean = rates.mean()
    # Remove the average binomial sampling variance from the observed variance.
    sampling_var = np.mean(mean * (1 - mean) / totals[keep])
    true_var = max(rates.var() - sampling_var, 1e-6)
    strength = mean * (1 - mean) / true_var - 1
    strength = max(strength, 1e-3)
    return mean * strength, (1 - mean) * strength


def bayesian_mean(positives, totals, alpha, beta):
    """Posterior mean under a Beta(alpha, beta) prior (empirical Bayes shrinkage)."""
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    return (positives + alpha) / (totals + alpha + beta)


def bayesian_lower_bound(positives, totals, alpha, beta, quantile=0.05):
    """Lower posterior quantile: shrinkage plus an explicit penalty for uncertainty."""
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    return stats.beta.ppf(quantile, positives + alpha, totals - positives + beta)


def popularity(positives, totals):
    """Number of ratings. Ignores quality entirely; a common production baseline."""
    return np.asarray(totals, dtype=float)
