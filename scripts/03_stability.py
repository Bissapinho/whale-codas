"""Step 3. Does K change with the sample size, the days, the units, the clan?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from codas.data import ROOT, expert_labels, five_click, load, represent
from codas.models import (agreement, fit_gmm, gmm_select, hdbscan_labels, n_groups, one_percent,
                          ward_path)

N_INIT, JOBS, REPEATS = 40, 14, 20
SIZES = (300, 600, 1000, 2000, 4000)


def one(sub, info, seed):
    """All methods on one subset of codas (log ICIs, standardised on that subset)."""
    x, expert = represent(sub, "log"), expert_labels(sub)
    info = {**info, "n": len(sub)}
    out = []
    for crit, k in gmm_select(x, N_INIT, seed).items():
        lab = fit_gmm(x, k, N_INIT, seed).predict(x)
        out.append({**info, "method": crit.upper(), "k": k, "ari": agreement(expert, lab)[0]})
    for name, size in (("HDBSCAN 1%", one_percent(len(x))), ("HDBSCAN 15", 15), ("HDBSCAN 50", 50)):
        lab = hdbscan_labels(x, size)
        out.append({**info, "method": name, "k": n_groups(lab), "ari": agreement(expert, lab)[0]})
    cuts, sil = ward_path(x, 25)
    k = max(sil, key=sil.get)
    out.append({**info, "method": "Ward", "k": k, "ari": agreement(expert, cuts[k])[0]})
    return out


def subsets(five):
    """Subsets without replacement: a bootstrap would repeat codas, and HDBSCAN reads
    repeated points as very dense regions."""
    days = np.sort(five["Date"].unique())
    for rep in range(REPEATS):
        rng = np.random.default_rng([3, rep])
        for n in SIZES:
            yield five.iloc[rng.choice(len(five), n, replace=False)], ("size", n), rep
        for share in (0.5, 0.8):
            chosen = rng.choice(days, round(share * len(days)), replace=False)
            by_day = five[five["Date"].isin(chosen)]
            yield by_day, ("days", share), rep
            # Same number of codas, drawn one by one: the only difference is the day structure.
            rows = five.iloc[rng.choice(len(five), len(by_day), replace=False)]
            yield rows, ("rows matched to days", share), rep
    for unit in sorted(five["Unit"].unique()):
        yield five[five["Unit"] != unit], ("without unit", unit), 0
    for rep in range(5):
        yield five, ("full", "all"), rep
        yield five[five["Clan"] == "EC1"], ("full", "EC1 only"), rep
        yield five[~five["is_noise"]], ("full", "noise removed"), rep
        yield five_click(load(), twins=True), ("full", "twins kept"), rep


if __name__ == "__main__":
    tasks = sorted(subsets(five_click(load())), key=lambda t: -len(t[0]))
    res = Parallel(JOBS, verbose=5)(
        delayed(one)(s.reset_index(drop=True), {"test": t, "level": lv, "rep": r}, r)
        for s, (t, lv), r in tasks)
    df = pd.DataFrame([row for r in res for row in r])
    df.to_csv(ROOT / "results" / "03_stability.csv", index=False)
    g = df.groupby(["test", "level", "method"])["k"]
    print(g.agg(lambda k: f"{k.median():g} [{k.min()}-{k.max()}]").unstack().to_string())
