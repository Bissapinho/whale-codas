"""Download, check, load and represent the Dominica coda dataset."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "DominicaCodas.csv"
COMMIT = "7228c8eed2cc27ddd23b74c51aeccec9d762389e"
URL = ("https://raw.githubusercontent.com/pratyushasharma/sw-combinatoriality/"
       f"{COMMIT}/data/DominicaCodas.csv")
SHA256 = "53dd44fbfb0040da93656aa44883954f3abe18dd6539e90c625af86a96db6b45"
ICIS = [f"ICI{i}" for i in range(1, 10)]
ICI4 = ICIS[:4]
REPRESENTATIONS = ("raw", "log", "norm")
TWIN_TOL = 0.0005  # seconds


def download():
    """Fetch the CSV once. Refuse a file whose checksum is not the expected one."""
    if not CSV.exists():
        content = urllib.request.urlopen(URL, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded file does not match the expected SHA-256")
        CSV.parent.mkdir(exist_ok=True)
        CSV.write_bytes(content)
    return CSV


def load():
    """All codas. Dates come in two formats (04/03/2005 and 02-03-2015), day first."""
    if not CSV.exists():
        raise FileNotFoundError("Run scripts/00_data.py first")
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{CSV} does not match the expected SHA-256")
    df = pd.read_csv(CSV, encoding="utf-8-sig", dtype={"IDN": str})
    df["Date"] = pd.to_datetime(df["Date"].str.replace("-", "/"), format="%d/%m/%Y")
    df["is_noise"] = df["CodaType"].str.contains("NOISE")
    return df


def twin_groups(df, tol=TWIN_TOL):
    """Same id for 5-click codas of the same day whose four ICIs all agree within tol.

    Whales do not repeat a rhythm to half a millisecond. Such pairs look like one coda
    annotated twice, for example from two recorders.
    """
    pairs = cKDTree(df[ICI4].to_numpy()).query_pairs(tol, p=np.inf, output_type="ndarray")
    day = df["Date"].to_numpy()
    pairs = pairs[day[pairs[:, 0]] == day[pairs[:, 1]]]
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(df), len(df)))
    return connected_components(graph, directed=False)[1]


def five_click(df, noise=True, clan=None, twins=False):
    """5-click codas with four positive ICIs, so padding zeros never enter a model.

    Codas annotated twice are kept once (the copy with a known whale if there is one),
    unless twins=True.
    """
    df = df[(df["nClicks"] == 5) & (df[ICI4] > 0).all(axis=1)].reset_index(drop=True)
    if not twins:
        order = (df["IDN"] == "0").sort_values(kind="stable").index
        first = pd.Series(twin_groups(df)).loc[order].drop_duplicates().index
        df = df.loc[first.sort_values()]
    if not noise:
        df = df[~df["is_noise"]]
    if clan:
        df = df[df["Clan"] == clan]
    return df.reset_index(drop=True)


def expert_labels(df):
    """Published types, with every noise label merged into one group."""
    return df["CodaType"].where(~df["is_noise"], "NOISE").to_numpy()


# Orthonormal basis of the plane "coordinates sum to zero" in R^4.
_HELMERT = np.array([[1, -1, 0, 0], [1, 1, -2, 0], [1, 1, 1, -3]], float)
_HELMERT /= np.linalg.norm(_HELMERT, axis=1, keepdims=True)


def represent(df, kind):
    """Feature matrix.

    raw   ICIs in seconds, each column standardised
    log   log ICIs, each column standardised
    norm  ICIs / duration (rhythm without tempo). The four shares sum to 1, so a full
          covariance would be singular: we rotate them to 3 coordinates, which keeps all
          distances, then divide by one common scale.
    """
    x = df[ICI4].to_numpy(float)
    if kind == "raw":
        return (x - x.mean(0)) / x.std(0)
    if kind == "log":
        x = np.log(x)
        return (x - x.mean(0)) / x.std(0)
    if kind == "norm":
        x = (x / x.sum(1, keepdims=True)) @ _HELMERT.T
        return (x - x.mean(0)) / np.sqrt(x.var(0).mean())
    raise ValueError(kind)
