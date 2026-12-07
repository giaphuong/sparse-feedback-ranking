"""Load MovieLens ratings and build a time-based train/test split."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_ratings(data_dir=DATA_DIR):
    """MovieLens 1M: 1,000,209 ratings (1-5 stars) of 3,706 movies by 6,040 users."""
    path = Path(data_dir) / "ml-1m" / "ratings.dat"
    if not path.exists():
        print(f"Downloading MovieLens 1M to {data_dir} ...")
        with urllib.request.urlopen(URL) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(data_dir)
    return pd.read_csv(path, sep="::", engine="python",
                       names=["userId", "movieId", "rating", "timestamp"])


def temporal_split(ratings, positive_threshold=4.0, train_share=0.5, min_test=20):
    """Split ratings at a point in time and count feedback per item.

    Train = ratings before the cut-off: what a ranker would have seen.
    Test  = ratings after the cut-off: the item's "true" quality later on.

    Returns one row per evaluation item, with train counts and the test
    positive rate. An item is evaluated when it has at least one train rating
    and at least `min_test` test ratings, so its test quality is reliable.
    """
    ratings = ratings.assign(positive=(ratings["rating"] >= positive_threshold).astype(int))
    cutoff = ratings["timestamp"].quantile(train_share)
    train = ratings[ratings["timestamp"] < cutoff]
    test = ratings[ratings["timestamp"] >= cutoff]

    train_counts = train.groupby("movieId")["positive"].agg(train_pos="sum", train_n="count")
    test_counts = test.groupby("movieId")["positive"].agg(test_pos="sum", test_n="count")
    items = train_counts.join(test_counts, how="inner")
    items = items[items["test_n"] >= min_test].copy()
    items["test_rate"] = items["test_pos"] / items["test_n"]
    return items, train
