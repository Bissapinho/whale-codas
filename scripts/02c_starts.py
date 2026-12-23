"""Step 2c. The failed first attempt: EM started from k-means, on 5 truly Gaussian types.

Compares scikit-learn's default starts with codas.models.fit_gmm on the same samples."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.mixture import GaussianMixture

from codas.data import ROOT, expert_labels, five_click, load, represent
from codas.models import gmm_select
from codas.simulate import simulate, type_parameters

N, REPEATS, JOBS = 3000, 20, 8


def one(params, rep):
    x, _ = simulate(params, "gaussian", N, np.random.default_rng([24, rep]))
    x = (x - x.mean(0)) / x.std(0)
    bic = [GaussianMixture(k, n_init=10, max_iter=500, random_state=rep).fit(x).bic(x)
           for k in range(1, 13)]
    return [{"rep": rep, "starts": "10 k-means", "k": 1 + int(np.argmin(bic))},
            {"rep": rep, "starts": "40 short k-means++", "k": gmm_select(x, 40, rep)["bic"]}]


if __name__ == "__main__":
    five = five_click(load())
    params = type_parameters(represent(five, "log"), expert_labels(five))
    res = Parallel(JOBS)(delayed(one)(params, r) for r in range(REPEATS))
    df = pd.DataFrame([row for r in res for row in r])
    df.to_csv(ROOT / "results" / "02_starts.csv", index=False)
    print(df.groupby("starts")["k"].value_counts().unstack().to_string())
