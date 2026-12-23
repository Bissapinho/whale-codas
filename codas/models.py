"""Clustering methods and the rules that turn them into a number of groups K."""
import warnings

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def fit_gmm(x, k, n_init, seed, short=15, finalists=4):
    
    seeds = np.random.SeedSequence([seed, k]).generate_state(n_init)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        runs = [GaussianMixture(k, init_params="k-means++", max_iter=short, random_state=int(s),
                                warm_start=True).fit(x) for s in seeds]
        runs = sorted(runs, key=lambda m: -m.lower_bound_)[:finalists]
        runs = [m.set_params(max_iter=500).fit(x) for m in runs]
    return max(runs, key=lambda m: m.lower_bound_)


def gmm_scores(x, k, n_init, seed):
    m = fit_gmm(x, k, n_init, seed)
    r = m.predict_proba(x)
    entropy = -np.sum(r * np.log(np.clip(r, 1e-300, None)))
    bic = m.bic(x)
    return {"k": k, "loglik": m.score(x) * len(x), "aic": m.aic(x), "bic": bic,
            "icl": bic + 2 * entropy, "converged": m.converged_}


def gmm_select(x, n_init, seed, patience=6, k_max=60):
    best = {"bic": (np.inf, 0), "icl": (np.inf, 0)}
    for k in range(1, min(k_max, len(x) // 10) + 1):
        row = gmm_scores(x, k, n_init, seed)
        best = {c: min(best[c], (row[c], k)) for c in best}
        if k - max(v[1] for v in best.values()) >= patience:
            break
    return {c: v[1] for c, v in best.items()}


def hdbscan_labels(x, min_cluster_size):
    return HDBSCAN(min_cluster_size=int(min_cluster_size), copy=True).fit_predict(x)


def n_groups(labels):
    """Number of clusters, noise (-1) not counted."""
    return len(set(labels) - {-1})


def one_percent(n):
    """HDBSCAN rule fixed in advance: a type must hold at least 1% of the codas."""
    return max(10, round(0.01 * n))


def ward_path(x, k_max):

    tree = linkage(x, "ward")
    cuts = {k: fcluster(tree, k, "maxclust") for k in range(2, k_max + 1)}
    fine = cuts[k_max] - 1
    member = np.eye(fine.max() + 1)[fine]
    sums = np.vstack([cdist(x[i:i + 500], x) @ member for i in range(0, len(x), 500)])
    sil = {}
    for k, cut in cuts.items():
        groups, own = np.unique(cut, return_inverse=True)
        parent = np.zeros(fine.max() + 1, int)
        parent[fine] = own
        total = sums @ np.eye(len(groups))[parent]
        size = np.bincount(own)
        rows = np.arange(len(x))
        inside = total[rows, own] / np.maximum(size[own] - 1, 1)
        mean = total / size
        mean[rows, own] = np.inf
        outside = mean.min(1)
        s = (outside - inside) / np.maximum(inside, outside)
        sil[k] = float(np.where(size[own] > 1, s, 0).mean())
    return cuts, sil


def ward_select(x, k_max):
    _, sil = ward_path(x, k_max)
    return max(sil, key=sil.get)


def agreement(expert, labels):
    keep = expert != "NOISE"
    return adjusted_rand_score(expert, labels), adjusted_rand_score(expert[keep], labels[keep])
