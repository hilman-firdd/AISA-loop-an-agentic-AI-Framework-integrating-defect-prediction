"""RQ1a: metric variant of the DPA on NASA MDP / PROMISE (JM1, KC1, PC1).

Protocol (manuscript Section 3.8): stratified 10-fold CV repeated 10 times,
paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and
Vargha-Delaney A12 effect sizes.

Usage:
    python experiments/rq1_promise.py --data-dir <dir with JM1.arff ...> --out results/rq1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aisqa.data.promise import load_arff  # noqa: E402
from aisqa.dpa.metric_dpa import make_baselines, make_metric_dpa  # noqa: E402
from aisqa.metrics import classification_metrics  # noqa: E402
from aisqa import stats as st  # noqa: E402

METRICS = ["accuracy", "recall", "fpr", "mcc", "auc"]
DPA = "DPA metric variant"


def run_dataset(ds, n_splits=10, n_repeats=10, seed=42):
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(ds.X, ds.y)):
        models = {DPA: make_metric_dpa(seed + fold), **make_baselines(seed + fold)}
        for name, model in models.items():
            model.fit(ds.X[tr], ds.y[tr])
            score = model.predict_proba(ds.X[te])[:, 1]
            pred = (score >= 0.5).astype(int)
            m = classification_metrics(ds.y[te], pred, score)
            rows.append({"dataset": ds.name, "fold": fold, "model": name, **m})
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """DPA vs each baseline, per dataset; Holm correction within dataset."""
    out = []
    for dname, g in df.groupby("dataset"):
        piv = g.pivot(index="fold", columns="model", values=metric)
        pvals, a12s = {}, {}
        for b in [c for c in piv.columns if c != DPA]:
            pvals[b] = st.wilcoxon_paired(piv[DPA], piv[b])
            a12s[b] = st.a12(piv[DPA], piv[b])
        adj = st.holm(pvals)
        for b in pvals:
            out.append({"dataset": dname, "metric": metric, "baseline": b,
                        "dpa_mean": piv[DPA].mean(), "baseline_mean": piv[b].mean(),
                        "p_raw": pvals[b], "p_holm": adj[b], "A12": a12s[b],
                        "magnitude": st.a12_magnitude(a12s[b])})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["JM1", "KC1", "PC1"])
    ap.add_argument("--out", default="results/rq1")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, frames = [], []
    for name in args.datasets:
        ds = load_arff(Path(args.data_dir) / f"{name}.arff", name)
        summaries.append(ds.summary())
        t0 = time.time()
        df = run_dataset(ds, n_repeats=args.repeats)
        df.to_csv(out / f"folds_{name}.csv", index=False)
        frames.append(df)
        print(f"[{name}] {len(df)} rows in {time.time() - t0:.0f}s", flush=True)

    folds = pd.concat(frames)
    agg = folds.groupby(["dataset", "model"])[METRICS].agg(["mean", "std"]).round(4)
    agg.to_csv(out / "summary_by_dataset.csv")
    overall = folds.groupby("model")[METRICS].mean().round(4)
    overall.to_csv(out / "summary_mean_over_datasets.csv")
    tests = pd.concat([compare(folds, m) for m in ["mcc", "auc", "recall", "fpr", "accuracy"]])
    tests.to_csv(out / "stat_tests.csv", index=False)
    (out / "datasets.json").write_text(json.dumps(summaries, indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(agg.to_string())
    print(overall.to_string())
    print(tests[tests.metric == "mcc"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
