import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from sklearn.metrics import silhouette_score

from codas.data import expert_labels, five_click, load, represent
from codas.models import gmm_select, hdbscan_labels, n_groups, one_percent, ward_path, ward_select
from codas.simulate import SHAPES, simulate, standard_noise, type_parameters


@pytest.mark.parametrize("shape", SHAPES)
def test_noise_has_unit_covariance(shape):
    z = standard_noise(shape, 400_000, 4, np.random.default_rng(0))
    assert np.allclose(z.mean(0), 0, atol=0.02)
    assert np.allclose(np.cov(z.T), np.eye(4), atol=0.05)


def test_every_method_finds_well_separated_gaussians():
    params = [(0.2, 20 * np.eye(5, 4)[j], np.eye(4)) for j in range(5)]
    x, z = simulate(params, "gaussian", 1000, np.random.default_rng(0))
    assert len(set(z)) == 5
    k = gmm_select(x, 10, 0)
    assert k["bic"] == 5 and k["icl"] == 5
    assert ward_select(x, 10) == 5
    assert n_groups(hdbscan_labels(x, one_percent(len(x)))) == 5


def test_bic_finds_five_gaussians_when_one_is_rare():
    """Full k-means starts gave K = 6 here: they never isolate the 1% type."""
    five = five_click(load())
    params = type_parameters(represent(five, "log"), expert_labels(five))
    for rep in (3, 4):
        x, _ = simulate(params, "gaussian", 3000, np.random.default_rng([9, 3000, rep]))
        assert gmm_select((x - x.mean(0)) / x.std(0), 40, rep)["bic"] == 5


def test_fast_silhouette_matches_scikit_learn():
    x = np.random.default_rng(1).standard_normal((1200, 4))
    cuts, sil = ward_path(x, 15)
    for k, cut in cuts.items():
        assert sil[k] == pytest.approx(silhouette_score(x, cut), abs=1e-9)
