import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from rmp import cohens_d, compare, eta_squared, label_gender, load


def test_unclear_gender_is_not_counted_as_female():
    male, female = pd.Series([1, 0, 1, 0]), pd.Series([0, 1, 1, 0])
    assert list(label_gender(male, female)) == ["male", "female", "unknown", "unknown"]


def test_load_filters_rows_and_leaves_gaps_alone():
    df = load()
    assert len(df) == 52371
    assert df.num_ratings.min() >= 2
    assert df.retake_pct.isna().sum() == 52371 - 12160


def test_cohens_d_on_a_known_case():
    a, b = np.array([2., 4., 6.]), np.array([0., 2., 4.])
    assert cohens_d(a, b) == pytest.approx(1.0)


def test_compare_ignores_missing_values():
    out = compare(pd.Series([1., 2., 3., np.nan]), pd.Series([1., 2., 3.]))
    assert out["n_a"] == 3 and out["diff"] == 0


def test_eta_squared_limits():
    assert eta_squared([np.array([1., 1.]), np.array([5., 5.])]) == pytest.approx(1.0)
    assert eta_squared([np.array([1., 3.]), np.array([1., 3.])]) == pytest.approx(0.0)
