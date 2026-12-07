"""Ranking metrics. `scores` is what the ranker predicts; `relevance` is the
item quality measured later on held-out data."""

import numpy as np
from scipy import stats


def _order(scores, rng=None):
    """Indices sorted by descending score, with random tie-breaking."""
    scores = np.asarray(scores, dtype=float)
    rng = rng or np.random.default_rng(0)
    jitter = rng.random(len(scores))
    return np.lexsort((jitter, -scores))


def ndcg_at_k(scores, relevance, k):
    relevance = np.asarray(relevance, dtype=float)
    k = min(k, len(relevance))
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = np.sum(relevance[_order(scores)[:k]] * discounts)
    ideal = np.sum(np.sort(relevance)[::-1][:k] * discounts)
    return dcg / ideal if ideal > 0 else 0.0


def precision_at_k(scores, relevance, k, top_share=0.2):
    """Share of the top-k items that belong to the truly best `top_share` of items."""
    relevance = np.asarray(relevance, dtype=float)
    threshold = np.quantile(relevance, 1 - top_share)
    top = _order(scores)[:k]
    return np.mean(relevance[top] >= threshold)


def kendall_tau(scores, relevance):
    return stats.kendalltau(scores, relevance).statistic


def low_support_share(scores, totals, k, max_total=10):
    """Share of the top-k slots given to items with at most `max_total` ratings.

    This measures exposure of new or long-tail items, which smoothing suppresses.
    """
    totals = np.asarray(totals)
    top = _order(scores)[:k]
    return np.mean(totals[top] <= max_total)
