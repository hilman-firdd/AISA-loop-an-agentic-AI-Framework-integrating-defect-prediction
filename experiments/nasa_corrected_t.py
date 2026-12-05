"""Exploratory dependence-aware comparison on the NASA MDP folds (manuscript Sec. 4.1).

Repeated 10x10 cross-validation reuses observations, so fold-level Wilcoxon tests overstate
significance. This applies the corrected resampled t-test of Nadeau & Bengio (2003): variance
inflated by (1/n + n_test/n_train), with n_test/n_train = 1/9, df = n-1, Holm per dataset.

    python experiments/nasa_corrected_t.py --results results/rq1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as ss

from common import ROOT  # noqa: F401  (puts the repo root on sys.path)
from aisqa import stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/rq1")
ap.add_argument("--metric", default="mcc")
a = ap.parse_args()
base = "DPA metric variant"
rows = []
for f in sorted(Path(a.results).glob("folds_*.csv")):
    df = pd.read_csv(f)
    ds = df.dataset.iloc[0]
    ref = df[df.model == base].set_index("fold")[a.metric]
    raw = {}
    for m in sorted(set(df.model) - {base}):
        d = (ref - df[df.model == m].set_index("fold")[a.metric]).dropna().values
        n = len(d)
        t = d.mean() / np.sqrt((1 / n + 1 / 9) * d.var(ddof=1))
        raw[m] = (d.mean(), 2 * ss.t.sf(abs(t), n - 1))
    adj = st.holm({m: v[1] for m, v in raw.items()})
    rows += [dict(dataset=ds, baseline=m, mean_diff_dpa_minus_baseline=v[0], p_raw=v[1], p_holm=adj[m])
             for m, v in raw.items()]
out = pd.DataFrame(rows)
print(out.round(4).to_string(index=False))
out.to_csv(Path(a.results) / "stat_tests_corrected_t.csv", index=False)
