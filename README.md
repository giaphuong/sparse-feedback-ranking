# Ranking under sparse feedback

**How should a platform rank items when most of them have only a handful of ratings?**

Marketplaces, maps and catalogues all rank items by user feedback, and almost all of
them face the same problem: a new restaurant with two 5-star reviews looks better than
an established one with 4.7 stars from 3,000 reviews. Ranking by the raw average
rewards noise. This project measures, on real rating data, how much that costs and how
well standard corrections fix it.

I compare five ways of turning (positive ratings, total ratings) into a ranking score:

| Ranker | Idea |
|---|---|
| Raw mean | share of positive ratings |
| Popularity | number of ratings (ignores quality) |
| Wilson lower bound | lower end of the 95% Wilson score interval |
| Bayesian mean (EB) | posterior mean under a Beta prior fitted to the catalogue (empirical Bayes) |
| Bayesian lower bound (EB) | 5th percentile of the same posterior |

## Set-up

- **Data:** [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/), 1,000,209 ratings of 3,706 movies by 6,040 users. A rating of 4 or 5 stars counts as positive.
- **Time-based split:** ratings before the median timestamp are what the ranker sees (train). Ratings after it measure each item's *future* quality (test). This avoids scoring a ranker on the same ratings it was built from.
- **Evaluation items:** 2,691 movies with at least 1 train rating and at least 20 test ratings.
- **Ground truth:** the test positive rate of each item.
- **Metrics:** NDCG@10 and @50, Precision@20 (share of the top 20 that are truly in the best 20%), Kendall tau, and 95% bootstrap confidence intervals over items (1,000 resamples).
- **Controlled sparsity:** to simulate earlier, sparser moments, each train rating is kept with probability 1%–50% (20 random seeds per level). Items keep their natural differences in popularity.

## Results

### 1. With all train data, smoothing removes most of the error

| Ranker | NDCG@10 | 95% CI | NDCG@50 | Precision@20 | Kendall tau |
|---|---|---|---|---|---|
| Raw mean | 0.769 | 0.627–0.982 | 0.892 | 0.85 | 0.779 |
| Popularity | 0.888 | 0.840–0.924 | 0.875 | 0.85 | 0.235 |
| Wilson lower bound | 0.975 | 0.955–0.995 | **0.981** | **1.00** | 0.764 |
| Bayesian mean (EB) | **0.981** | 0.962–0.994 | 0.977 | **1.00** | **0.786** |
| Bayesian lower bound (EB) | 0.975 | 0.952–0.995 | 0.978 | **1.00** | 0.773 |

Raw mean has the widest confidence interval: its top 10 depends on which low-support
items happen to have lucky early ratings.

### 2. The sparser the data, the larger the gap

![NDCG@10 as feedback accumulates](results/figures/sparsity_sweep.png)

| Median ratings per item | Raw mean | Popularity | Wilson LB | Bayesian mean | Bayesian LB |
|---|---|---|---|---|---|
| 1 | 0.651 | 0.856 | 0.894 | 0.894 | **0.900** |
| 5 | 0.660 | 0.871 | 0.928 | 0.926 | **0.929** |
| 11 | 0.670 | 0.871 | 0.946 | 0.944 | **0.948** |
| 53 | 0.623 | 0.886 | 0.968 | 0.961 | **0.969** |
| 107 (all data) | 0.769 | 0.888 | 0.975 | **0.981** | 0.975 |

NDCG@10, mean over 20 seeds. Standard deviations are in `results/sparsity_sweep.csv`.

- With **one rating per item**, smoothing improves NDCG@10 from 0.65 to 0.90 (+38%).
- Raw mean does not improve as data grows, because the long tail of low-support items keeps refilling its top 10.
- In sparse settings, methods that penalise uncertainty (Wilson, Bayesian lower bound) do slightly better than the posterior mean. With full data, the posterior mean is best: the uncertainty penalty is no longer needed.
- Popularity is a strong, stable baseline, but it plateaus because it never looks at quality.

### 3. The cost: smoothing hides genuinely good new items

At 10% of the train data (mean of 20 seeds):

| Ranker | Items with <=3 ratings in top 50 | Their true positive rate | Truly top-20% items with <=3 ratings | ...that reach the top 50 |
|---|---|---|---|---|
| Raw mean | 35.8 | 0.54 | 56.8 | 9.0 |
| Wilson / Bayesian / Popularity | 0.0 | n/a | 56.8 | 0.0 |

The raw mean fills 36 of the top 50 slots with low-support items whose true positive
rate (0.54) is close to the catalogue average (0.48), far from the best-20% threshold
(0.70). Smoothing removes this noise, but it also gives **zero** exposure to the ~57
low-support items that are truly excellent. A ranker that never shows these items
never collects the ratings that would prove them good: a feedback loop that favours
incumbents.

## Takeaways

1. **Never rank by the raw mean when support varies.** Any of the smoothed estimators recovers most of the lost quality, and the gain is largest exactly when data is scarce.
2. **Match the estimator to the regime.** Uncertainty penalties (Wilson, Bayesian lower bound) are safest for cold-start surfaces; the empirical Bayes posterior mean is best once most items have enough feedback.
3. **Smoothing is an exploitation-only policy.** It needs a separate exploration mechanism, such as reserved slots, Thompson sampling from the same Beta posterior, or upper confidence bounds for new items, to avoid locking out new entrants.

## Limitations and next steps

- Ground truth is the future positive rate, so evaluation is restricted to items with at least 20 future ratings. This under-represents items that never became popular.
- One domain (movies). Next: local-business and e-commerce data, where cold start is more severe.
- Binary feedback only. Next: ordinal ratings and position-bias-corrected click feedback.
- Exploration is identified as the fix but not yet evaluated. Next: an offline replay of Thompson sampling vs the lower-bound rankers.

## Reproduce

```bash
pip install -r requirements.txt
python run_experiments.py   # downloads MovieLens 1M on first run, about 10 seconds
pytest                      # unit tests for estimators and metrics
```

## Structure

```
sparse_ranking/
  estimators.py   raw mean, Wilson lower bound, empirical Bayes Beta prior and posterior
  metrics.py      NDCG@k, Precision@k, Kendall tau, low-support exposure
  data.py         MovieLens loader and time-based split
  experiment.py   full-data, sparsity sweep and long-tail experiments
run_experiments.py  runs everything and writes results/
tests/              unit tests
```

## Author

Truong Gia Phuong, MSc Business Analytics & AI, ESCP Business School, Paris.
