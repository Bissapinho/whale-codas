# How many coda types do sperm whales have?

Individual project for the Advanced Machine Learning course (MSc DSBA, CentraleSupélec / ESSEC).

Sperm whales talk in *codas*, short series of clicks. Published studies count a fixed number of
coda types. This project asks how much of that number comes from the whales, and how much from
the clustering method. The answer is in [report/report.pdf](report/report.pdf).

## Run it

Python 3.12.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Linux, macOS: .venv/bin/pip
.venv/Scripts/python scripts/run_all.py
.venv/Scripts/python -m pytest
```

| Script | What it does | Output |
|---|---|---|
| `00_data.py` | downloads the data, checks the SHA-256, describes the sample | `results/00_*` |
| `01_compare.py` | GMM (AIC, BIC, ICL), HDBSCAN, Ward on three representations | `results/01_*` |
| `02_simulation.py` | the same methods on simulated codas with 5 known types | `results/02_*` |
| `02b_rival.py` | 5 non-Gaussian types against 11 Gaussian types: can the methods tell? | `results/02_rival.csv` |
| `02c_starts.py` | why EM is not started from k-means here | `results/02_starts.csv` |
| `03_stability.py` | sample size, recording days, social units, clan | `results/03_*` |
| `04_settings.py` | HDBSCAN and OPTICS over their settings | `results/04_*` |
| `05_tempo.py` | the five "tempos" against the kernel bandwidth | `results/05_*` |
| `06_figures.py` | figures | `figures/` |
| `07_report.py` | builds the PDF, with its numbers read from `results/` | `report/` |

All seeds are fixed in the scripts.

## Data

Recordings of the Dominica Sperm Whale Project, published with Sharma et al. (2024),
[Contextual and combinatorial structure in sperm whale vocalisations](https://doi.org/10.1038/s41467-024-47221-8),
Nature Communications 15, 3617. The source repository has no licence, so the file is not copied
here: `00_data.py` downloads it from the authors' repository.
