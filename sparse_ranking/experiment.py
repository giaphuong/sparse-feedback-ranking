"""Experiments: compare estimators on the full data, under controlled sparsity,
and on long-tail exposure."""

import numpy as np
import pandas as pd

from . import estimators as est
from . import metrics as m


def build_rankers(alpha, beta):
    """All rankers under test, as name -> function(positives, totals)."""
    return {
        "Raw mean": est.raw_mean,
        "Popularity": est.popularity,
        "Wilson lower bound": est.wilson_lower_bound,
        "Bayesian mean (EB)": lambda p, n: est.bayesian_mean(p, n, alpha, beta),
        "Bayesian lower bound (EB)": lambda p, n: est.bayesian_lower_bound(p, n, alpha, beta),
    }


def evaluate(scores, relevance, totals):
    return {
        "NDCG@10": m.ndcg_at_k(scores, relevance, 10),
        "NDCG@50": m.ndcg_at_k(scores, relevance, 50),
        "Precision@20": m.precision_at_k(scores, relevance, 20),
        "Kendall tau": m.kendall_tau(scores, relevance),
        "Low-support share@50": m.low_support_share(scores, totals, 50),
    }


def full_data(items, rankers, n_boot=1000, seed=0):
    """Score every ranker on all train data, with bootstrap 95% CIs for NDCG@10."""
    rng = np.random.default_rng(seed)
    pos, n, rel = items["train_pos"].values, items["train_n"].values, items["test_rate"].values
    rows = []
    for name, rank in rankers.items():
        scores = rank(pos, n)
        row = {"Ranker": name, **evaluate(scores, rel, n)}
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(items), len(items))
            boot.append(m.ndcg_at_k(scores[idx], rel[idx], 10))
        row["NDCG@10 CI low"], row["NDCG@10 CI high"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def thin_counts(train, item_ids, keep_share, rng):
    """Keep each train rating independently with probability `keep_share`.

    Items keep their natural differences in support (popular items still have
    more ratings), but every item becomes sparser by the same factor.
    """
    train = train[train["movieId"].isin(item_ids)]
    kept = train[rng.random(len(train)) < keep_share]
    counts = kept.groupby("movieId")["positive"].agg(pos="sum", n="count")
    return counts.reindex(item_ids).fillna(0)


def sparsity_sweep(items, train, rankers, keep_shares=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0),
                   n_seeds=20, seed=0):
    """Simulate earlier, sparser moments in an item catalogue's life.

    Ranks are compared with the same future (test) quality at every level, so
    the curve shows how fast each estimator recovers the right order.
    """
    rng = np.random.default_rng(seed)
    rel = items["test_rate"].values
    rows = []
    for share in keep_shares:
        for s in range(n_seeds if share < 1.0 else 1):
            counts = thin_counts(train, items.index, share, rng)
            for name, rank in rankers.items():
                scores = rank(counts["pos"].values, counts["n"].values)
                rows.append({"Keep share": share, "Seed": s, "Ranker": name,
                             "Median ratings per item": float(np.median(counts["n"])),
                             "NDCG@10": m.ndcg_at_k(scores, rel, 10),
                             "NDCG@50": m.ndcg_at_k(scores, rel, 50),
                             "Kendall tau": m.kendall_tau(scores, rel)})
    return pd.DataFrame(rows)


def long_tail(items, train, rankers, keep_share=0.1, max_total=3, k=50, n_seeds=20, seed=0):
    """The cost of smoothing: exposure of items with very little feedback.

    At a sparse moment (`keep_share` of train ratings), compare for each ranker
    (a) how many top-k slots go to items with <= `max_total` ratings and
    (b) how good those items really are (mean future positive rate).
    Also reports how many low-support items are truly in the best 20%.
    """
    rng = np.random.default_rng(seed)
    rel = items["test_rate"].values
    best = rel >= np.quantile(rel, 0.8)
    rows = []
    for s in range(n_seeds):
        counts = thin_counts(train, items.index, keep_share, rng)
        low = counts["n"].values <= max_total
        for name, rank in rankers.items():
            top = np.argsort(-rank(counts["pos"].values, counts["n"].values), kind="stable")[:k]
            in_top = low[top]
            rows.append({"Ranker": name,
                         "Low-support items in top-50": in_top.sum(),
                         "Their true positive rate": rel[top][in_top].mean() if in_top.any() else np.nan,
                         "Low-support items truly in best 20%": (low & best).sum(),
                         "...of which reach top-50": (low & best)[top].sum()})
    return pd.DataFrame(rows).groupby("Ranker", sort=False).mean().round(2).reset_index()
