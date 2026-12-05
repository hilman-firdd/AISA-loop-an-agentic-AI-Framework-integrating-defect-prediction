"""Build LaTeX table bodies for the manuscript from the result files.

    python experiments/make_tables.py --results results > results/tables.tex
Missing result groups are skipped (their placeholders stay in the paper).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from common import read_jsonl

from aisqa import stats as st

f3 = lambda v: f"{v:.3f}"  # noqa: E731
f1 = lambda v: f"{v:.1f}"  # noqa: E731


def promise_tables(d: Path) -> str:
    if not (d / "summary_by_dataset.csv").exists():
        return ""
    ds = json.loads((d / "datasets.json").read_text())
    out = ["% --- Table 2 (PROMISE rows)"]
    for s in ds:
        out.append(f"{s['dataset']} (NASA MDP, D'') & Module, static metrics & "
                   f"{s['modules']:,} modules, {s['defect_rate_pct']:.1f}\\% defective & RQ1a\\\\")
    folds = pd.concat(pd.read_csv(p) for p in sorted(d.glob("folds_*.csv")))
    tests = pd.read_csv(d / "stat_tests.csv")
    out.append("% --- Table RQ1a: mean (SD) over 10x10 CV; no significance markers (dependent folds; see nasa_corrected_t.py)")
    order = ["DPA metric variant", "Logistic regression", "Naive Bayes", "Random forest"]
    for name in ["JM1", "KC1", "PC1"]:
        g = folds[folds.dataset == name]
        if g.empty:
            continue
        for i, m in enumerate(order):
            h = g[g.model == m]
            cells = [f"{h[c].mean():.3f} ({h[c].std():.3f})" for c in ["accuracy", "recall", "fpr", "mcc", "auc"]]
            star = ""   # no fold-level significance markers: folds are dependent (see nasa_corrected_t.py)
            out.append(f"{name if i == 0 else ''} & {m}{star} & " + " & ".join(cells) + "\\\\")
        out.append("\\hline")
    return "\n".join(out)


def d4j_tables(d: Path) -> str:
    """Delegates to analyze_d4j.py (bug-level pairing, Holm over the reference arms of each table);
    the full statistics are written to <results>/d4j_analysis/. The earlier median-over-seeds,
    135-pair version of this function was replaced because it did not match the manuscript."""
    if not list(d.glob("*.jsonl")):
        return ""
    import analyze_d4j
    return analyze_d4j.main(["--results", str(d), "--out", str(d.parent / "d4j_analysis")], quiet=True)


def ms_tables(d: Path) -> str:
    recs = [r for p in d.glob("*.jsonl") for r in read_jsonl(p)]
    if not recs:
        return ""
    df = pd.DataFrame(recs)
    out = ["% --- Table RQ3 (KM median MTTD in hours; escape = undetected at release gate)"]
    for cfg, g in df.groupby("config"):
        med = st.km_median(g.ttd_hours, g.detected.astype(int))
        esc = 100 * (1 - g.detected.mean())
        out.append(f"{cfg} & {f1(med)} & {f1(esc)} & --\\\\")
    if {"FULL", "B3"} <= set(df.config):
        a, b = df[df.config == "FULL"], df[df.config == "B3"]
        out.append(f"% H3 log-rank p={st.logrank(a.ttd_hours, a.detected, b.ttd_hours, b.detected):.4g}")
    if {"FULL", "B1"} <= set(df.config):
        m = df[df.config.isin(["FULL", "B1"])].pivot_table(index=["system", "defect", "seed"],
                                                          columns="config", values="detected").dropna()
        out.append(f"% H4 McNemar p={st.mcnemar_exact(m['FULL'].astype(bool), m['B1'].astype(bool)):.4g}")
    return "\n".join(out)


def autonomy(d: Path) -> str:
    rows = []
    for p in d.glob("*_decisions_for_review.csv"):
        rows += pd.read_csv(p, header=None, names=["system", "defect", "seed", "cycle", "test", "situation",
                                                  "action", "rationale", "rater1", "rater2"]).to_dict("records")
    df = pd.DataFrame(rows)
    if df.empty or df.rater1.isna().all():
        return "% RQ4: fill rater1/rater2 (accept|modify) in *_decisions_for_review.csv"
    acc = 100 * ((df.rater1 == "accept") & (df.rater2 == "accept")).mean()
    return f"% RQ4 autonomous decisions = {acc:.1f}%, Cohen kappa = {st.cohen_kappa(df.rater1, df.rater2):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    r = Path(a.results)
    for part in (promise_tables(r / "rq1"), d4j_tables(r / "d4j"), ms_tables(r / "ms"), autonomy(r / "ms")):
        if part:
            print(part)


if __name__ == "__main__":
    main()
