"""Step 2b. Two opposite worlds, one test: can the methods tell them apart?

World A  5 types with flat (non-Gaussian) shapes, plus background noise as in the real data.
World B  11 overlapping Gaussian types: the mixture that BIC selects on the real codas.
If both give the counts seen on real codas, those counts cannot say which world is true."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from codas.data import ROOT, expert_labels, five_click, load, represent
from codas.models import fit_gmm, gmm_select, hdbscan_labels, n_groups, one_percent
from codas.simulate import simulate, type_parameters

REPEATS, N_INIT, JOBS = 20, 40, 14


def one(world, params, noise, n, rep):
    rng = np.random.default_rng([22, len(params), rep])
    if world.startswith("A"):
        m = len(noise)  # as many noise codas as in the real sample
        x, z = simulate(params, "flat", n - m, rng)
        x = np.vstack([x, noise])
        z = np.append(z, np.full(m, len(params)))
    else:
        x, z = simulate(params, "gaussian", n, rng)
    x = (x - x.mean(0)) / x.std(0)
    base = {"world": world, "rep": rep}
    out = []
    for crit, k in gmm_select(x, N_INIT, rep).items():
        lab = fit_gmm(x, k, N_INIT, rep).predict(x)
        out.append({**base, "method": crit.upper(), "k": k, "ari": adjusted_rand_score(z, lab)})
    for name, size in (("HDBSCAN 1%", one_percent(n)), ("HDBSCAN 15", 15)):
        lab = hdbscan_labels(x, size)
        out.append({**base, "method": name, "k": n_groups(lab), "noise": np.mean(lab == -1),
                    "ari": adjusted_rand_score(z, lab)})
    return out


if __name__ == "__main__":
    five = five_click(load())
    x, expert = represent(five, "log"), expert_labels(five)
    curve = pd.read_csv(ROOT / "results" / "01_gmm_curve.csv").query("rep == 'log' and subset == 'all'")
    chosen = curve.loc[curve["bic"].idxmin()]
    g = fit_gmm(x, int(chosen["k"]), N_INIT, int(chosen["seed"]))
    worlds = {"A: 5 flat types + noise": type_parameters(x, expert),
              f"B: {g.n_components} Gaussian types": list(zip(g.weights_, g.means_, g.covariances_))}
    noise = x[expert == "NOISE"]
    res = Parallel(JOBS, verbose=5)(delayed(one)(w, p, noise, len(x), r)
                                    for w, p in worlds.items() for r in range(REPEATS))
    df = pd.DataFrame([row for r in res for row in r])
    df.to_csv(ROOT / "results" / "02_rival.csv", index=False)
    print(df.groupby(["world", "method"])[["k", "ari", "noise"]].agg(["median", "min", "max"]).round(2).to_string())
