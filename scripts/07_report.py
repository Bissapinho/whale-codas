"""Step 7. Collect every number quoted in the report, then build the PDF with Typst.

report.typ contains no result typed by hand: it reads report/numbers.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

import pandas as pd
import typst

from codas.data import ROOT

RES = ROOT / "results"
MINUS = "\u2212"


def num(v, d=0):
    """Text with thousands separators and a true minus sign."""
    return f"{v:,.{d}f}".replace("-", MINUS)


def span(k):
    """Median and 10%-90% range of a set of K values, e.g. '17 (15-19)'."""
    lo, mid, hi = k.quantile([0.1, 0.5, 0.9])
    lo, hi = round(lo), round(hi)
    return f"{mid:g}" if lo == hi == mid else f"{mid:g} ({lo}–{hi})"


def collect():
    s = json.loads((RES / "00_summary.json").read_text())
    n = {k: num(v) for k, v in s.items() if isinstance(v, int)}
    n |= {k: str(s[k]) for k in ("first_year", "last_year")}
    n["top5_share"] = num(100 * s["n5_top5_days_share"])
    types = pd.read_csv(RES / "00_types.csv").set_index("CodaType")
    n["types"] = {t: {"n": num(r["n"]), "share": num(100 * r["n"] / s["n5"]),
                      "duration": num(r["duration_mean"], 2)} for t, r in types.iterrows()}

    m = pd.read_csv(RES / "01_methods.csv")
    rows = {}
    for rep in ("raw", "log", "norm"):
        d = m[m["rep"] == rep]
        h = d[(d["method"] == "HDBSCAN") & d["setting"].isin([15, 25, 50, 100, 200])]
        rows[rep] = {"hdbscan_k": f"{h['k'].min()}–{h['k'].max()}",
                     "hdbscan_ari": f"{h['ari'].min():.2f}–{h['ari'].max():.2f}",
                     "hdbscan_noise": f"{100 * h['noise'].min():.0f}–{100 * h['noise'].max():.0f}"}
        for key, name in (("aic", "GMM, AIC"), ("bic", "GMM, BIC"), ("icl", "GMM, ICL"),
                          ("ward", "Ward, best silhouette"), ("ward5", "Ward, cut at the published 5")):
            r = d[d["method"] == name].iloc[0]
            rows[rep][key] = {"k": int(r["k"]), "ari": num(r["ari"], 2)}
            if key in ("aic", "bic", "icl"):
                lo, hi = int(r["k_seed_low"]), int(r["k_seed_high"])
                rows[rep][key]["range"] = str(lo) if lo == hi else f"{lo}–{hi}"
    n["methods"] = rows

    split = json.loads((RES / "01_split.json").read_text())
    n["split"] = {t: {"k": v["k_bic_inside"], "kurt": num(v["mean_excess_kurtosis"], 1),
                      "ami": num(v.get("ami_unit", 0), 2), "null": num(v.get("ami_null_day", 0), 2),
                      "p": num(v.get("p", 1), 3)} for t, v in split.items()}
    comp = pd.read_csv(RES / "01_bic_components_by_type.csv", index_col=0)
    n["components"] = {t: int((comp.idxmax(axis=1) == t).sum()) for t in comp.columns}

    cv = pd.read_csv(RES / "01_heldout.csv")
    top = cv.loc[cv.groupby(["split", "repeat"])["ll_per_coda"].idxmax()]
    mean = cv.groupby(["split", "k"])["ll_per_coda"].mean()
    n["cv"] = {sp: {"low": int(g["k"].min()), "high": int(g["k"].max()),
                    "at11": num(mean[sp][11], 2), "at5": num(mean[sp][5], 2),
                    "best": num(mean[sp].max(), 2)} for sp, g in top.groupby("split")}

    sim = pd.read_csv(RES / "02_simulation.csv")
    n["sim"] = {f"{sh}_{size}_{me}{'_equal' if b else ''}": span(g["k"])
                for (sh, size, me, b), g in sim.groupby(["shape", "n", "method", "balanced"])}
    n["sim_ari"] = {f"{sh}_{size}_{me}": num(g["ari"].median(), 2)
                    for (sh, size, me), g in sim[~sim["balanced"]].groupby(["shape", "n", "method"])}
    n["sim_exact"] = {f"{sh}_{size}_{me}": num(100 * (g["k"] == 5).mean())
                      for (sh, size, me), g in sim[~sim["balanced"]].groupby(["shape", "n", "method"])}

    rv = pd.read_csv(RES / "02_rival.csv")
    n["rival"] = {f"{w[0]}|{me}": {"k": span(g["k"]), "ari": num(g["ari"].median(), 2)}
                  for (w, me), g in rv.groupby(["world", "method"])}

    st = pd.read_csv(RES / "03_stability.csv")
    n["stab"] = {f"{t}|{lv}|{me}": span(g["k"]) for (t, lv, me), g in st.groupby(["test", "level", "method"])}
    unit = st[st["test"] == "without unit"].groupby("method")["k"].agg(["min", "max"])
    n["units"] = {me: str(r["min"]) if r["min"] == r["max"] else f"{r['min']}–{r['max']}"
                  for me, r in unit.iterrows()}

    t = json.loads((RES / "05_tempo.json").read_text())
    n["tempo"] = {"n": num(t["n"]), "k": t["k_authors_width"],
                  "day5": num(100 * t["bootstrap days"].get("5", 0)),
                  "scott": num(t["rules"]["Scott"]["width"], 3), "scott_k": t["rules"]["Scott"]["k"],
                  "silverman": num(t["rules"]["Silverman"]["width"], 3),
                  "silverman_k": t["rules"]["Silverman"]["k"]}
    tab = pd.read_csv(RES / "05_tempo.csv").query("test == 'all'")
    n["tempo"]["max"], n["tempo"]["min"] = int(tab["k"].max()), int(tab["k"].min())
    o = pd.read_csv(RES / "04_optics.csv").query("xi == 0.04 ")
    n["optics_noise"] = f"{100 * o['noise'].min():.0f}–{100 * o['noise'].max():.0f}"
    n["optics_best_ari"] = num(pd.read_csv(RES / "04_optics.csv")["ari"].max(), 2)
    k = pd.read_csv(RES / "02_starts.csv").query("starts == '10 k-means'")["k"]
    n["kmeans_wrong"] = f"{(k != 5).sum()} of {len(k)}"
    k = pd.read_csv(RES / "02_starts.csv").query("starts != '10 k-means'")["k"]
    n["new_right"] = f"{(k == 5).sum()} of {len(k)}"
    return n


if __name__ == "__main__":
    out = ROOT / "report"
    (out / "numbers.json").write_text(json.dumps(collect(), indent=1, ensure_ascii=False), encoding="utf-8")
    typst.compile(out / "report.typ", output=out / "report.pdf", root=ROOT)
    print("report/report.pdf built")
