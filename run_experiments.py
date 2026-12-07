"""Run every experiment and write tables and figures to results/."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sparse_ranking import data, estimators, experiment

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    RESULTS.joinpath("figures").mkdir(parents=True, exist_ok=True)

    ratings = data.load_ratings()
    items, train = data.temporal_split(ratings)
    train = train.assign(positive=(train["rating"] >= 4.0).astype(int))

    # The prior is fitted on the train period of the whole catalogue.
    catalogue = train.groupby("movieId")["positive"].agg(pos="sum", n="count")
    alpha, beta = estimators.fit_beta_prior(catalogue["pos"], catalogue["n"])
    rankers = experiment.build_rankers(alpha, beta)

    print(f"Ratings: {len(ratings):,} | evaluation items: {len(items):,}")
    print(f"Fitted Beta prior: alpha={alpha:.2f}, beta={beta:.2f} "
          f"(mean {alpha / (alpha + beta):.3f}, strength {alpha + beta:.1f})")
    print(f"Evaluation items with <=10 train ratings: {(items['train_n'] <= 10).mean():.1%}\n")

    full = experiment.full_data(items, rankers)
    full.round(3).to_csv(RESULTS / "full_data.csv", index=False)
    print("1) Full train data\n", full.round(3).to_string(index=False), "\n")

    sweep = experiment.sparsity_sweep(items, train, rankers)
    summary = (sweep.groupby(["Keep share", "Ranker"])["NDCG@10"]
               .agg(["mean", "std"]).unstack("Ranker").round(3))
    summary.to_csv(RESULTS / "sparsity_sweep.csv")
    median_n = sweep.groupby("Keep share")["Median ratings per item"].mean()
    print("2) Sparsity sweep, NDCG@10 (mean over seeds)\n",
          summary["mean"].assign(**{"median n": median_n}).to_string(), "\n")

    tail = experiment.long_tail(items, train, rankers)
    tail.to_csv(RESULTS / "long_tail.csv", index=False)
    print("3) Long-tail exposure at 10% of train data (mean of 20 seeds)\n", tail.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in rankers:
        mean = summary["mean"][name]
        std = summary["std"][name].fillna(0)
        x = median_n.loc[mean.index]
        ax.plot(x, mean.values, marker="o", label=name)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Median ratings per item seen by the ranker (log scale)")
    ax.set_ylabel("NDCG@10 against future quality")
    ax.set_title("Ranking quality as feedback accumulates")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "sparsity_sweep.png", dpi=160)


if __name__ == "__main__":
    main()
