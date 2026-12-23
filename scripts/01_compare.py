"""Step 1. How many groups does each method find, in each representation?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import GroupKFold, KFold

from codas.data import REPRESENTATIONS, ROOT, expert_labels, five_click, load, represent
from codas.models import (agreement, fit_gmm, gmm_scores, hdbscan_labels, n_groups,
                          one_percent, ward_path)

SEED, N_INIT, K_MAX, JOBS = 0, 40, 25, 16
SEEDS = range(5)  # EM stops in local optima: 5 x 40 starts for every K
SIZES = (15, 25, 50, 100, 200)
OUT = ROOT / "results"


def heldout(x, train, test, k, seed):
    """Mean log-likelihood per coda on codas the mixture has not seen."""
    return fit_gmm(x[train], k, 20, seed).score_samples(x[test]).sum()


def cv_tasks(x, days, repeats=5, folds=5):
    for rep in range(repeats):
        splitters = {"day": GroupKFold(folds, shuffle=True, random_state=rep),
                     "row": KFold(folds, shuffle=True, random_state=rep)}
        for name, s in splitters.items():
            for train, test in s.split(x, groups=days if name == "day" else None):
                for k in range(1, K_MAX + 1):
                    yield name, rep, k, train, test


def permutation_ami(comp, unit, day, n=1000, seed=0):
    """AMI between components and units, against a null that reassigns units to whole days."""
    rng = np.random.default_rng(seed)
    observed = adjusted_mutual_info_score(unit, comp)
    pairs = pd.DataFrame({"u": unit, "d": day}).astype(str).agg("|".join, axis=1)
    codes, names = pd.factorize(pairs)
    owner = np.array([p.split("|")[0] for p in names])
    null = [adjusted_mutual_info_score(rng.permutation(owner)[codes], comp) for _ in range(n)]
    return observed, float(np.mean(null)), float((1 + np.sum(np.array(null) >= observed)) / (n + 1))


if __name__ == "__main__":
    five = five_click(load())
    expert = expert_labels(five)
    days = five["Date"].astype("int64").to_numpy()
    xs = {rep: represent(five, rep) for rep in REPRESENTATIONS}
    subsets = {("log", "no noise"): represent(five_click(load(), noise=False), "log")}
    run = Parallel(JOBS)

    # 1. Gaussian mixtures: AIC, BIC, ICL
    data = {(rep, "all"): x for rep, x in xs.items()} | subsets
    jobs = [(key, k, s) for k in range(K_MAX, 0, -1) for key in data for s in SEEDS]
    rows = run(delayed(gmm_scores)(data[key], k, N_INIT, s) for key, k, s in jobs)
    seeds = pd.DataFrame([{"rep": key[0], "subset": key[1], "seed": s, **r}
                          for (key, _, s), r in zip(jobs, rows)])
    seeds.sort_values(["rep", "subset", "seed", "k"]).to_csv(OUT / "01_gmm_seeds.csv", index=False)
    # The mixture kept for each K is the one with the highest likelihood over all starts.
    table = seeds.loc[seeds.groupby(["rep", "subset", "k"])["loglik"].idxmax()]
    table.to_csv(OUT / "01_gmm_curve.csv", index=False)

    def best(rep, crit, subset="all"):
        t = table[(table["rep"] == rep) & (table["subset"] == subset)]
        row = t.loc[t[crit].idxmin()]
        return int(row["k"]), int(row["seed"])

    def seed_range(rep, crit, subset="all"):
        t = seeds[(seeds["rep"] == rep) & (seeds["subset"] == subset)]
        k = t.loc[t.groupby("seed")[crit].idxmin(), "k"]
        return int(k.min()), int(k.max())

    # 2. HDBSCAN and Ward
    out = []
    for rep, x in xs.items():
        for size in (*SIZES, one_percent(len(x))):
            lab = hdbscan_labels(x, size)
            a, b = agreement(expert, lab)
            out.append({"rep": rep, "method": "HDBSCAN", "setting": size, "k": n_groups(lab),
                        "noise": np.mean(lab == -1), "ari": a, "ari_no_noise": b})
        cuts, sil = ward_path(x, K_MAX)
        pd.Series(sil, name="silhouette").rename_axis("k").to_csv(OUT / f"01_ward_{rep}.csv")
        for name, k in [("Ward, best silhouette", max(sil, key=sil.get)), ("Ward, cut at the published 5", 5)]:
            a, b = agreement(expert, cuts[k])
            out.append({"rep": rep, "method": name, "setting": k, "k": k, "noise": 0.0,
                        "ari": a, "ari_no_noise": b})
        for crit in ("aic", "bic", "icl"):
            k, s = best(rep, crit)
            low, high = seed_range(rep, crit)
            lab = fit_gmm(x, k, N_INIT, s).predict(x)
            a, b = agreement(expert, lab)
            out.append({"rep": rep, "method": f"GMM, {crit.upper()}", "setting": np.nan,
                        "k": k, "noise": 0.0, "ari": a, "ari_no_noise": b,
                        "k_seed_low": low, "k_seed_high": high})
    pd.DataFrame(out).to_csv(OUT / "01_methods.csv", index=False)

    # 3. Which published type does BIC split, and do the pieces follow social units?
    x = xs["log"]
    k, s = best("log", "bic")
    comp = fit_gmm(x, k, N_INIT, s).predict(x)
    pd.crosstab(comp, expert).to_csv(OUT / "01_bic_components_by_type.csv")
    split = {}
    for name in ("1+1+3", "5R1", "5R2", "5R3", "2+3"):
        m = expert == name
        kmax = 10 if m.sum() > 200 else 5
        r = run(delayed(gmm_scores)(x[m], k, N_INIT, SEED) for k in range(1, kmax + 1))
        k = 1 + int(np.argmin([q["bic"] for q in r]))
        z = (x[m] - x[m].mean(0)) / x[m].std(0)
        split[name] = {"n": int(m.sum()), "k_bic_inside": k, "k_max": kmax,
                       "mean_abs_skew": float(np.abs((z ** 3).mean(0)).mean()),
                       "mean_excess_kurtosis": float((z ** 4).mean(0).mean() - 3)}
        if k > 1:
            lab = fit_gmm(x[m], k, N_INIT, SEED).predict(x[m])
            obs, null, p = permutation_ami(lab, five["Unit"].to_numpy()[m], days[m])
            split[name] |= {"ami_unit": obs, "ami_null_day": null, "p": p}
    (OUT / "01_split.json").write_text(json.dumps(split, indent=2))

    # 4. Held-out likelihood: random rows against whole days
    tasks = list(cv_tasks(x, days))
    val = run(delayed(heldout)(x, tr, te, k, SEED) for _, _, k, tr, te in tasks)
    cv = pd.DataFrame([{"split": s, "repeat": r, "k": k, "ll": v, "n": len(te)}
                       for (s, r, k, _, te), v in zip(tasks, val)])
    cv = cv.groupby(["split", "repeat", "k"])[["ll", "n"]].sum().reset_index()
    cv["ll_per_coda"] = cv["ll"] / cv["n"]
    cv.drop(columns=["ll", "n"]).to_csv(OUT / "01_heldout.csv", index=False)

    print(pd.DataFrame(out).round(3).to_string())
    print("BIC without published noise", best("log", "bic", "no noise"), seed_range("log", "bic", "no noise"))
    print(table.pivot_table(index="k", columns=["rep", "subset"], values="bic").round(0).to_string())
    print(json.dumps(split, indent=1))
    print(cv.loc[cv.groupby(["split", "repeat"])["ll_per_coda"].idxmax()].to_string())
