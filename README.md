# What drives RateMyProfessors ratings?

I tested common claims about RateMyProfessors: that men get better scores, that easy professors get better scores, that "hot" professors get better scores. The file has 70,004 professors with ratings, and I use the 52,371 who have at least two.

**The short version**

- With this much data almost every test comes out significant, so I report effect sizes next to p-values. The gender gap in average rating has p < 0.000000001 and is worth **0.06 points on a 5-point scale**.
- Difficulty matters much more. It explains 32% of the variation in ratings on its own (r = -0.57).
- Professors with a "pepper" (the old hotness badge) score 0.83 points higher, a gap of 0.93 standard deviations. That is an association. Students who like a professor may also be the ones who hand out peppers.
- Average rating and "would take again" are close to the same thing (r = 0.88).

![Effect sizes](figures/effect_sizes.png)

## The mistake I found when I came back to this

The first version was a class project for Principles of Data Science at NYU in December 2024. It reported a correlation of 0.32 between rating and "would take again". That looked low, since both questions ask roughly whether you liked the class.

The cause was my own cleaning step. "Would take again" is missing for 77% of professors, and I had filled every gap with the median. That gave 40,211 professors the same made-up value, which flattens any relationship. On the 12,160 professors with a real value, the correlation is **0.88**.

![Same relationship, before and after](figures/retake_imputation.png)

Other changes from the class version:

| Class version | Now | Why |
|---|---|---|
| Everyone not marked male counted as female | 13,747 professors with unclear gender kept as "unknown" | The file has two gender flags, and both can be on or off |
| p-values only | Cohen's d, confidence intervals and eta-squared | At 52,371 rows a p-value mostly tells you the sample is big |
| One 70/30 split, scaler fitted on all rows | 5-fold cross-validation, scaler inside the pipeline | No information leaks from the held-out rows |
| "Would take again" used as a predictor after filling | Left out of the main model, shown separately | It is nearly the target itself |

## Results

| Question | Result |
|---|---|
| Do men get higher ratings? | Yes, by 0.064 points (95% CI 0.044 to 0.085, d = 0.06) |
| Do men get more "would take again"? | Yes, 78.5% vs 76.0% (d = 0.10) |
| Do more ratings mean better ratings? | No useful relationship (r = 0.04, and -0.03 on ranks) |
| Are harder professors rated lower? | Yes, r = -0.57 |
| Are professors with online ratings scored lower? | Yes, by 0.13 points (d = 0.12) |
| Does the subject matter? | A little. It explains 3.3% of the variation across 250 subjects |
| Can we predict the rating? | R² 0.32 from difficulty alone, 0.40 with pepper, online, gender and rating count |
| Can we predict who gets a pepper? | AUC 0.73 from rating alone, 0.76 with everything (34% have one) |

The gender gap stays small if I raise the cutoff: d is 0.06 at 5 ratings, 0.09 at 10 and 0.11 at 20.

![Difficulty and rating](figures/difficulty.png)

## Run it

```bash
pip install -r requirements.txt
python analysis.py      # writes results/results.json and figures/
python -m pytest
```

`rmp.py` has the loading and statistics functions, `analysis.py` answers the questions in order.

## Limits

- These are averages per professor, so I can't adjust for who the reviewers were or which class they took.
- People choose to leave reviews. The data says how reviewers behave, not how all students feel.
- "Number of ratings" stands in for experience. It also depends on class size and how long the page has existed.

Data: RateMyProfessors averages supplied with the course.
