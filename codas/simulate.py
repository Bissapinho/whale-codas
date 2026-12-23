"""Synthetic codas with a known number of types (5)."""
import numpy as np

SHAPES = ("gaussian", "flat", "skewed", "heavy")
TRUE_K = 5


def type_parameters(x, expert):
    """Weight, mean and covariance of each published type, noise excluded.

    The published labels only set plausible positions, sizes and spreads. The truth of the
    simulation is the generator, not the labels.
    """
    names = [t for t in sorted(set(expert)) if t != "NOISE"]
    total = sum((expert == t).sum() for t in names)
    return [((expert == t).sum() / total, x[expert == t].mean(0), np.cov(x[expert == t].T))
            for t in names]


def standard_noise(shape, n, d, rng):
    """n x d noise with mean 0 and identity covariance, so only the shape changes."""
    if shape == "gaussian":
        return rng.standard_normal((n, d))
    if shape == "flat":  # uniform in a ball, excess kurtosis -6 / (d + 4) = -0.75 in 4-D
        z = rng.standard_normal((n, d))
        radius = rng.random((n, 1)) ** (1 / d)
        return z / np.linalg.norm(z, axis=1, keepdims=True) * radius * np.sqrt(d + 2)
    if shape == "skewed":  # centred gamma, skewness 1.41, excess kurtosis 3
        return (rng.gamma(2.0, size=(n, d)) - 2.0) / np.sqrt(2.0)
    if shape == "heavy":  # multivariate Student t, 5 degrees of freedom
        t = rng.standard_normal((n, d)) / np.sqrt(rng.chisquare(5, size=(n, 1)) / 5)
        return t * np.sqrt(3 / 5)
    raise ValueError(shape)


def simulate(params, shape, n, rng, balanced=False):
    """Draw n codas from the five types. Returns features and true type."""
    w = np.array([p[0] for p in params])
    if balanced:
        w = np.full(len(w), 1 / len(w))
    z = rng.choice(len(params), size=n, p=w)
    x = np.empty((n, len(params[0][1])))
    for j, (_, mean, cov) in enumerate(params):
        m = z == j
        x[m] = mean + standard_noise(shape, m.sum(), x.shape[1], rng) @ np.linalg.cholesky(cov).T
    return x, z
