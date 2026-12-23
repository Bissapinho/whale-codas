import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

from codas.data import ICI4, ICIS, expert_labels, five_click, load, represent, twin_groups


@pytest.fixture(scope="module")
def df():
    return load()


def test_shape_and_known_counts(df):
    assert len(df) == 8719
    assert df.drop(columns="is_noise").shape[1] == 18
    assert not df.isna().any().any()
    assert df["is_noise"].sum() == 600
    assert (df["IDN"] == "0").sum() == 5705
    assert df["Clan"].value_counts().to_dict() == {"EC1": 7770, "EC2": 949}


def test_mixed_date_formats_are_merged(df):
    assert df["Date"].nunique() == 97
    assert df["Date"].dt.year.between(2005, 2016).all()


def test_duration_is_sum_of_icis(df):
    assert (df["Duration"] - df[ICIS].sum(axis=1)).abs().max() < 0.01


def test_click_count_matches_icis_except_known_rows(df):
    """Three noise codas break the rule; none has 5 clicks."""
    odd = df[(df[ICIS] > 0).sum(axis=1) != df["nClicks"] - 1]
    assert len(odd) == 3 and odd["is_noise"].all()
    assert (odd["nClicks"] != 5).all()


def test_five_click_subset(df):
    five = five_click(df)
    assert len(five_click(df, twins=True)) == 6383
    assert len(five) == 6383 - 292
    assert len(set(twin_groups(five))) == len(five)
    assert (five[ICI4] > 0).all().all()
    assert not five_click(df, noise=False)["is_noise"].any()
    assert set(five_click(df, clan="EC1")["Clan"]) == {"EC1"}
    assert len(set(expert_labels(five))) == 6


def test_representations(df):
    five = five_click(df)
    for kind, dim in [("raw", 4), ("log", 4), ("norm", 3)]:
        x = represent(five, kind)
        assert x.shape == (len(five), dim) and np.isfinite(x).all()
        assert np.linalg.matrix_rank(np.cov(x.T)) == dim


def test_norm_keeps_distances_and_ignores_tempo(df):
    five = five_click(df).head(200)
    share = five[ICI4].to_numpy() / five[ICI4].sum(axis=1).to_numpy()[:, None]
    x = represent(five, "norm")
    d_share = np.linalg.norm(share[0] - share[1:], axis=1)
    d_x = np.linalg.norm(x[0] - x[1:], axis=1)
    assert np.allclose(d_x / d_share, d_x[0] / d_share[0])
    slower = five.copy()
    slower[ICI4] *= 2
    assert np.allclose(represent(slower, "norm"), x)
