"""Runs every question and writes results/results.json and the figures.

    python analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rmp import compare, eta_squared, load

SEED = 7
HERE = Path(__file__).parent
FIG, OUT = HERE / "figures", HERE / "results"
INK, BLUE, ORANGE, GREY = "#222222", "#2a78d6", "#d9622b", "#b8b8b8"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888"})

df = load()
res = {"professors": len(df), "gender_counts": df.gender.value_counts().to_dict(),
       "retake_missing": df.retake_pct.isna().mean()}

# ---------------------------------------------------------------- comparisons
male, female = df[df.gender == "male"], df[df.gender == "female"]
res["gender"] = {c: compare(male[c], female[c])
                 for c in ["avg_rating", "avg_difficulty", "retake_pct", "pepper"]}
res["online"] = compare(df[df.any_online == 0].avg_rating, df[df.any_online == 1].avg_rating)
res["pepper"] = compare(df[df.pepper == 1].avg_rating, df[df.pepper == 0].avg_rating)

# --------------------------------------------------------------- correlations
r, p = stats.pearsonr(df.avg_difficulty, df.avg_rating)
res["difficulty_r"] = r
res["experience_r"] = stats.pearsonr(df.num_ratings, df.avg_rating)[0]
res["experience_spearman"] = stats.spearmanr(df.num_ratings, df.avg_rating)[0]

seen = df.dropna(subset=["retake_pct"])
filled = df.retake_pct.fillna(df.retake_pct.median())
res["retake"] = {"n_observed": len(seen),
                 "r_observed": stats.pearsonr(seen.avg_rating, seen.retake_pct)[0],
                 "r_median_filled": stats.pearsonr(df.avg_rating, filled)[0]}

# ----------------------------------------------------------- rating by subject
counts = df.major.value_counts()
big = df[df.major.isin(counts[counts >= 10].index)]
groups = [g.avg_rating.values for _, g in big.groupby("major")]
f = stats.f_oneway(*groups)
res["major"] = {"majors": len(groups), "F": f.statistic, "p": f.pvalue,
                "eta_squared": eta_squared(groups)}

# --------------------------------------------------- predicting average rating
cv = KFold(5, shuffle=True, random_state=SEED)
nums = ["avg_difficulty", "num_ratings", "pepper", "any_online"]


def reg_scores(X, y, model):
    s = cross_validate(model, X, y, cv=cv, scoring=["r2", "neg_root_mean_squared_error"])
    return {"r2": s["test_r2"].mean(), "rmse": -s["test_neg_root_mean_squared_error"].mean()}


def with_gender(columns):
    return make_column_transformer((StandardScaler(), columns),
                                   (OneHotEncoder(drop=["unknown"]), ["gender"]))


full = make_pipeline(with_gender(nums), LinearRegression())
y = df.avg_rating
res["rating_model"] = {
    "mean_only_rmse": y.std(),
    "difficulty_only": reg_scores(df[["avg_difficulty"]], y, LinearRegression()),
    "all_but_retake": reg_scores(df[nums + ["gender"]], y, full),
    "with_retake_observed_only": reg_scores(
        seen[nums + ["retake_pct", "gender"]], seen.avg_rating,
        make_pipeline(with_gender(nums + ["retake_pct"]), LinearRegression())),
    "all_but_retake_same_rows": reg_scores(seen[nums + ["gender"]], seen.avg_rating, full),
}
full.fit(df[nums + ["gender"]], y)
names = [n.split("__")[-1] for n in full[0].get_feature_names_out()]
res["rating_model"]["coefficients"] = dict(zip(names, full[-1].coef_))

# ------------------------------------------------------- predicting the pepper
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
clf_cols = ["avg_rating", "avg_difficulty", "num_ratings", "any_online"]
only = make_pipeline(StandardScaler(), LogisticRegression())
every = make_pipeline(with_gender(clf_cols), LogisticRegression())
auc = lambda m, X: cross_validate(m, X, df.pepper, cv=skf, scoring="roc_auc")["test_score"].mean()
res["pepper_model"] = {"base_rate": df.pepper.mean(),
                       "auc_rating_only": auc(only, df[["avg_rating"]]),
                       "auc_all": auc(every, df[clf_cols + ["gender"]])}

# ----------------------------------- does the answer depend on the row filter?
res["filter_check"] = []
for k in (2, 5, 10, 20):
    d = df[df.num_ratings >= k]
    s = d.dropna(subset=["retake_pct"])
    m, w = d[d.gender == "male"], d[d.gender == "female"]
    res["filter_check"].append({
        "min_ratings": k, "professors": len(d),
        "difficulty_r": d.avg_rating.corr(d.avg_difficulty),
        "retake_r": s.avg_rating.corr(s.retake_pct),
        "gender_d": compare(m.avg_rating, w.avg_rating)["cohens_d"]})

OUT.mkdir(exist_ok=True), FIG.mkdir(exist_ok=True)
(OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))

# -------------------------------------------------------------------- figures
rows = [("Has a pepper vs not", res["pepper"]["cohens_d"]),
        ("No online ratings vs some", res["online"]["cohens_d"]),
        ("Men vs women: would take again", res["gender"]["retake_pct"]["cohens_d"]),
        ("Men vs women: average rating", res["gender"]["avg_rating"]["cohens_d"])][::-1]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.barh([a for a, _ in rows], [b for _, b in rows], color=BLUE, height=.55)
for i, (_, v) in enumerate(rows):
    ax.text(v + .015, i, f"{v:.2f}", va="center", color=INK)
ax.axvline(.2, color=GREY, ls="--", lw=1)
ax.text(.215, .9, "0.2 is usually called small", color="#666666", fontsize=8.5)
ax.set_xlim(0, 1.08), ax.set_xlabel("Difference in standard deviations (Cohen's d)")
ax.set_title("All four p-values are below 0.00001. Only one gap is large.", loc="left", fontsize=11)
fig.tight_layout(), fig.savefig(FIG / "effect_sizes.png"), plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, sharex=True)
for ax, x, v, t, c in [
        (axes[0], df.avg_rating, filled, f"Missing values set to the median\nr = {res['retake']['r_median_filled']:.2f}, {len(df):,} professors", ORANGE),
        (axes[1], seen.avg_rating, seen.retake_pct, f"Only professors with a real value\nr = {res['retake']['r_observed']:.2f}, {len(seen):,} professors", BLUE)]:
    ax.scatter(x, v, s=3, alpha=.12, color=c, linewidths=0, rasterized=True)
    ax.set_title(t, loc="left", fontsize=10.5), ax.set_xlabel("Average rating")
axes[0].set_ylabel("Would take again (%)")
fig.tight_layout(), fig.savefig(FIG / "retake_imputation.png"), plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 3.7))
edges = np.arange(.95, 5.16, .2)
hb = ax.hist2d(df.avg_difficulty, df.avg_rating, bins=[edges, edges], cmap="Blues", cmin=1, norm="log")[3]
xs = np.array([1, 5])
b = np.polyfit(df.avg_difficulty, df.avg_rating, 1)
ax.plot(xs, np.polyval(b, xs), color=ORANGE, lw=2)
ax.set_xlabel("Average difficulty"), ax.set_ylabel("Average rating")
ax.set_title(f"Harder professors get lower ratings (r = {res['difficulty_r']:.2f})", loc="left", fontsize=11)
fig.colorbar(hb, label="Professors (log scale)"), fig.tight_layout()
fig.savefig(FIG / "difficulty.png"), plt.close(fig)

print(json.dumps(res, indent=2, default=lambda v: round(float(v), 4)))
