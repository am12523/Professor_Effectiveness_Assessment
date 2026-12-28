"""Loading and statistics helpers for the RateMyProfessors analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).parent / "data"
NUM_COLS = ["avg_rating", "avg_difficulty", "num_ratings", "pepper",
            "retake_pct", "online_ratings", "male", "female"]
QUAL_COLS = ["major", "university", "state"]


def load(min_ratings=2):
    """Join the two files and keep professors with at least `min_ratings` ratings.

    Nothing is imputed. After the filter the only column with gaps is
    retake_pct (77% missing), and each test uses the rows where it exists.
    """
    num = pd.read_csv(DATA / "rmpCapstoneNum.csv", header=None, names=NUM_COLS)
    qual = pd.read_csv(DATA / "rmpCapstoneQual.csv", header=None, names=QUAL_COLS)
    df = pd.concat([num, qual], axis=1)
    df = df[df["num_ratings"] >= min_ratings].copy()
    df["gender"] = label_gender(df["male"], df["female"])
    df["any_online"] = (df["online_ratings"] > 0).astype(int)
    return df.reset_index(drop=True)


def label_gender(male, female):
    """The file has two flags. Both on or both off means we don't know."""
    return np.select([(male == 1) & (female == 0), (female == 1) & (male == 0)],
                     ["male", "female"], default="unknown")


def cohens_d(a, b):
    """Difference in means divided by the root mean of the two variances."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def compare(a, b):
    """Welch t-test plus the parts the p-value leaves out."""
    a, b = a.dropna(), b.dropna()
    test = stats.ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval(0.95)
    return {"n_a": len(a), "n_b": len(b), "mean_a": a.mean(), "mean_b": b.mean(),
            "diff": a.mean() - b.mean(), "ci_low": ci.low, "ci_high": ci.high,
            "t": test.statistic, "p": test.pvalue, "cohens_d": cohens_d(a, b)}


def eta_squared(groups):
    """Share of total variance that sits between the groups."""
    everything = np.concatenate(groups)
    grand = everything.mean()
    between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups)
    return between / ((everything - grand) ** 2).sum()
