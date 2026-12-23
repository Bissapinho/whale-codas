"""Step 0. Download the data, check it, and describe it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json

import pandas as pd

from codas.data import ICIS, ROOT, download, five_click, load, twin_groups

download()
df = load()
five = five_click(df)
full = five_click(df, twins=True)
group = twin_groups(full)
twin = full[pd.Series(group).duplicated(keep=False)].assign(g=lambda d: group[d.index])
out = ROOT / "results"
out.mkdir(exist_ok=True)

per_day = five.groupby("Date").size().sort_values(ascending=False)
summary = {
    "n_codas": len(df),
    "n_days": int(df["Date"].nunique()),
    "first_year": int(df["Date"].dt.year.min()),
    "last_year": int(df["Date"].dt.year.max()),
    "n_noise": int(df["is_noise"].sum()),
    "n_idn_zero": int((df["IDN"] == "0").sum()),
    "n_ec1": int((df["Clan"] == "EC1").sum()),
    "n_ec2": int((df["Clan"] == "EC2").sum()),
    "max_abs_duration_minus_ici_sum": float((df["Duration"] - df[ICIS].sum(axis=1)).abs().max()),
    "n5_labelled_5_clicks": int((df["nClicks"] == 5).sum()),
    "n5_with_twins": len(full),
    "n5_twins_removed": len(full) - len(five),
    "n5_twin_groups_two_units": int((twin.groupby("g")["Unit"].nunique() > 1).sum()),
    "n5_twin_groups_two_types": int((twin.groupby("g")["CodaType"].nunique() > 1).sum()),
    "n5": len(five),
    "n5_noise": int(five["is_noise"].sum()),
    "n5_ec1": int((five["Clan"] == "EC1").sum()),
    "n5_ec2": int((five["Clan"] == "EC2").sum()),
    "n5_days": int(five["Date"].nunique()),
    "n5_days_ec2": int(five.loc[five["Clan"] == "EC2", "Date"].nunique()),
    "n5_top_day": int(per_day.iloc[0]),
    "n5_top5_days_share": float(per_day.iloc[:5].sum() / len(five)),
}
(out / "00_summary.json").write_text(json.dumps(summary, indent=2))

types = five.groupby("CodaType").agg(
    n=("ICI1", "size"), EC1=("Clan", lambda c: (c == "EC1").sum()),
    EC2=("Clan", lambda c: (c == "EC2").sum()),
    **{f"{c}_mean": (c, "mean") for c in ICIS[:4]},
    duration_mean=("Duration", "mean"), duration_sd=("Duration", "std"))
types.sort_values("n", ascending=False).round(4).to_csv(out / "00_types.csv")
five.groupby(["Clan", "Unit"]).agg(n=("ICI1", "size"), days=("Date", "nunique"))\
    .to_csv(out / "00_units.csv")
print(json.dumps(summary, indent=2))
print(types.to_string())
