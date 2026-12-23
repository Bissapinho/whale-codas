"""Step 2. Simulated codas with 5 known types: how many does each method find?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from codas.data import ROOT, expert_labels, five_click, load, represent
from codas.models import fit_gmm, gmm_select, hdbscan_labels, n_groups, one_percent, ward_path
from codas.simulate import SHAPES, simulate, type_parameters

SIZES, REPEATS, N_INIT, JOBS = (300, 1000, 3000, 6000), 20, 40, 14


def one(params, shape, n, balanced, rep):
    seed = [2, SHAPES.index(shape), n, int(balanced), rep]
    x, z = simulate(params, shape, n, np.random.default_rng(seed), balanced)
    x = (x - x.mean(0)) / x.std(0)
    base = {"shape": shape, "n": n, "balanced": balanced, "rep": rep}
    out = []
    for crit, k in gmm_select(x, N_INIT, rep).items():
        lab = fit_gmm(x, k, N_INIT, rep).predict(x)
        out.append({**base, "method": crit.upper(), "k": k, "ari": adjusted_rand_score(z, lab)})
    for name, size in (("HDBSCAN 1%", one_percent(n)), ("HDBSCAN 15", 15)):
        lab = hdbscan_labels(x, size)
        out.append({**base, "method": name, "k": n_groups(lab), "ari": adjusted_rand_score(z, lab)})
    cuts, sil = ward_path(x, 25)
    k = max(sil, key=sil.get)
    out.append({**base, "method": "Ward", "k": k, "ari": adjusted_rand_score(z, cuts[k])})
    return out


if __name__ == "__main__":
    five = five_click(load())
    params = type_parameters(represent(five, "log"), expert_labels(five))
    # Large samples first, so that no worker is left with a long job at the end.
    # Real type sizes at every n; equal type sizes as a check at n = 3000 only.
    cells = [(n, False) for n in SIZES] + [(3000, True)]
    grid = [(n, s, b, r) for n, b in sorted(cells, reverse=True)
            for s, r in itertools.product(SHAPES, range(REPEATS))]
    res = Parallel(JOBS, verbose=5)(delayed(one)(params, s, n, b, r) for n, s, b, r in grid)
    df = pd.DataFrame([row for r in res for row in r])
    df.to_csv(ROOT / "results" / "02_simulation.csv", index=False)
    print(df.groupby(["balanced", "method", "shape", "n"])["k"].median().unstack().to_string())
