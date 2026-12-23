"""Step 5. The five 'tempos' of Sharma et al. (2024): modes of a kernel density of durations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

import numpy as np
import pandas as pd

from codas.data import ROOT, load

GRID = np.arange(0.1, 1.76, 0.01)  # the grid of the authors' notebook
WIDTHS = np.round(np.arange(0.010, 0.1001, 0.0025), 4)
AUTHORS, REPEATS = 0.035, 200


def modes(durations, width, grid=GRID):
    """Local maxima of a Gaussian KDE. Durations are first counted in 1 ms bins (fast)."""
    centres = np.arange(0.1005, 1.75, 0.001)
    counts = np.histogram(durations, np.arange(0.1, 1.7505, 0.001))[0]
    dens = np.exp(-0.5 * ((grid[:, None] - centres) / width) ** 2) @ counts
    inside = dens[1:-1]
    return grid[1:-1][(inside > dens[:-2]) & (inside > dens[2:])]


if __name__ == "__main__":
    df = load()
    ec1 = df[(df["Clan"] == "EC1") & df["Duration"].between(0.1, 1.75, inclusive="neither")]
    dur, day = ec1["Duration"].to_numpy(), ec1["Date"].to_numpy()
    out = ROOT / "results"
    rng = np.random.default_rng(5)
    days = np.unique(day)
    groups = [dur[day == d] for d in days]

    rows = []
    for w in WIDTHS:
        rows.append({"width": w, "test": "all", "k": len(modes(dur, w))})
    for r in range(REPEATS):
        by_row = rng.choice(dur, len(dur))
        by_day = np.concatenate([groups[i] for i in rng.integers(len(days), size=len(days))])
        for w in WIDTHS:
            rows.append({"width": w, "test": "bootstrap rows", "rep": r, "k": len(modes(by_row, w))})
            rows.append({"width": w, "test": "bootstrap days", "rep": r, "k": len(modes(by_day, w))})
    for u in sorted(ec1["Unit"].unique()):
        rows.append({"width": AUTHORS, "test": f"without {u}",
                     "k": len(modes(dur[(ec1["Unit"] != u).to_numpy()], AUTHORS))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "05_tempo.csv", index=False)

    n, sd = len(dur), dur.std(ddof=1)
    iqr = np.subtract(*np.percentile(dur, [75, 25]))
    rules = {"Scott": 1.06 * sd * n ** -0.2, "Silverman": 0.9 * min(sd, iqr / 1.34) * n ** -0.2}
    at = table[table["width"] == AUTHORS]
    summary = {"n": n, "modes_at_authors_width": modes(dur, AUTHORS).round(2).tolist(),
               "k_authors_width": len(modes(dur, AUTHORS)),
               "rules": {r: {"width": float(w), "k": len(modes(dur, w))} for r, w in rules.items()}}
    for t in ("bootstrap rows", "bootstrap days"):
        k = at.loc[at["test"] == t, "k"]
        summary[t] = {str(a): float(b) for a, b in k.value_counts(normalize=True).sort_index().items()}
    summary["leave_one_unit_out"] = {t[8:]: int(k) for t, k in zip(at["test"], at["k"]) if t.startswith("without")}
    (out / "05_tempo.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(table[table.test == "all"][["width", "k"]].T.to_string())
