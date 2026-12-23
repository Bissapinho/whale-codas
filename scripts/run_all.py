"""Run every step in order: python scripts/run_all.py  (about an hour on 16 cores)."""
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
# One thread per process: the steps already run many processes in parallel.
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
for step in ("00_data", "01_compare", "02_simulation", "02b_rival", "02c_starts",
             "03_stability", "04_settings", "05_tempo",
             "06_figures", "07_report"):
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, str(here / f"{step}.py")], check=True, env=env)
