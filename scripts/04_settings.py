"""Step 4. How much does the count depend on the setting of a density method?

A. HDBSCAN over its minimum cluster size, on the three representations.
B. OPTICS with the xi of Gero et al. (2016), the method behind the published labels. This was an
   attempt to rebuild the labels, and it fails: scikit-learn's version calls most codas noise.
   Gero et al. used ELKI, on codas of all lengths. It says nothing about their labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import OPTICS, cluster_optics_xi

from codas.data import (ICI4, REPRESENTATIONS, ROOT, expert_labels, five_click, load,
                        represent)
from codas.models import agreement, hdbscan_labels, n_groups

XIS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3)
SIZES = (10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 125, 150, 200, 250, 300, 400)
MIN_SAMPLES = (10, 20, 50, 100, 200)


def hdbscan_row(x, expert, rep, size):
    lab = hdbscan_labels(x, size)
    return {"rep": rep, "min_cluster_size": size, "k": n_groups(lab),
            "noise": np.mean(lab == -1), "ari": agreement(expert, lab)[0]}


def recovered(expert, lab):
    """Published types with more than half of their codas in one group that they dominate."""
    table = pd.crosstab(lab, expert)
    table = table[table.index != -1]
    return [t for t in table.columns if t != "NOISE"
            and table[t].max() > 0.5 * (expert == t).sum() and table.loc[table[t].idxmax()].idxmax() == t]


def sweep(x, expert, min_samples):
    o = OPTICS(min_samples=min_samples).fit(x)
    out = []
    for xi in XIS:
        lab, _ = cluster_optics_xi(reachability=o.reachability_, predecessor=o.predecessor_,
                                   ordering=o.ordering_, min_samples=min_samples, xi=xi)
        a, b = agreement(expert, lab)
        out.append({"min_samples": min_samples, "xi": xi, "k": n_groups(lab),
                    "noise": np.mean(lab == -1), "ari": a, "ari_no_noise": b})
    return out


if __name__ == "__main__":
    five = five_click(load())
    x, expert = five[ICI4].to_numpy(), expert_labels(five)
    h = pd.DataFrame(Parallel(4)(delayed(hdbscan_row)(represent(five, r), expert, r, s)
                                 for r in REPRESENTATIONS for s in SIZES))
    h.to_csv(ROOT / "results" / "04_hdbscan.csv", index=False)
    print(h.pivot(index="min_cluster_size", columns="rep").round(2).to_string())
    content = []
    for name, sub in (("all", five), ("EC1", five_click(load(), clan="EC1"))):
        z, e = represent(sub, "log"), expert_labels(sub)
        for size in (15, 50, 60, 100, 200):
            lab = hdbscan_labels(z, size)
            content.append({"codas": name, "min_cluster_size": size, "k": n_groups(lab),
                            "recovered": " ".join(recovered(e, lab))})
    content = pd.DataFrame(content)
    content.to_csv(ROOT / "results" / "04_content.csv", index=False)
    print(content.to_string())
    res = Parallel(len(MIN_SAMPLES))(delayed(sweep)(x, expert, m) for m in MIN_SAMPLES)
    df = pd.DataFrame([row for r in res for row in r])
    df.to_csv(ROOT / "results" / "04_optics.csv", index=False)
    print(df.pivot(index="xi", columns="min_samples", values="k").to_string())
    print(df.pivot(index="xi", columns="min_samples", values="noise").round(2).to_string())
    print(df.pivot(index="xi", columns="min_samples", values="ari").round(2).to_string())
