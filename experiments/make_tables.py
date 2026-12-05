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
    out.append("% --- Table RQ1a: mean (SD) over 10x10 CV; +/- = baseline MCC significantly higher/lower than DPA (Holm p<0.05)")
    order = ["DPA metric variant", "Logistic regression", "Naive Bayes", "Random forest"]
    for name in ["JM1", "KC1", "PC1"]:
        g = folds[folds.dataset == name]
        if g.empty:
            continue
        for i, m in enumerate(order):
            h = g[g.model == m]
            cells = [f"{h[c].mean():.3f} ({h[c].std():.3f})" for c in ["accuracy", "recall", "fpr", "mcc", "auc"]]
            star = ""
            if m != order[0]:
                t = tests[(tests.dataset == name) & (tests.metric == "mcc") & (tests.baseline == m)]
                if len(t) and t.p_holm.iloc[0] < 0.05:
                    # + : baseline MCC significantly higher than DPA; - : significantly lower
                    star = "$^{+}$" if t.baseline_mean.iloc[0] > t.dpa_mean.iloc[0] else "$^{-}$"
            out.append(f"{name if i == 0 else ''} & {m}{star} & " + " & ".join(cells) + "\\\\")
        out.append("\\hline")
    return "\n".join(out)


def d4j_tables(d: Path) -> str:
    recs = [r for p in d.glob("*.jsonl") for r in read_jsonl(p)]
    if not recs:
        return ""
    out = ["% --- Table RQ1b (Defects4J, median over seeds of the per-bug mean)"]
    pred = pd.DataFrame([r for r in recs if r["rq"] == "RQ1b"])
    if not pred.empty:
        g = pred.groupby(["config", "seed"])[["accuracy", "recall", "fpr", "mcc"]].mean()
        for cfg, h in g.groupby(level=0):
            out.append(f"Defects4J & {cfg} & " + " & ".join(f3(h[c].median()) for c in
                                                         ["accuracy", "recall", "fpr", "mcc"]) + "\\\\")
    gen = pd.DataFrame([r for r in recs if r["rq"] == "RQ2"])
    if not gen.empty:
        out.append("% --- Table RQ2")
        gen["valid_per_hour"] = gen.apply(
            lambda r: sum(o != "invalid" for o in r["outcomes"]) / max(r["wall_time_s"] / 3600, 1e-9), axis=1)
        agg = gen.groupby(["config", "seed"]).agg(valid=("valid_ratio", "mean"), cov=("coverage", "mean"),
                                                   bugs=("defect_detected", "sum"),
                                                   vph=("valid_per_hour", "mean"))
        for cfg, h in agg.groupby(level=0):
            out.append(f"{cfg} & {f1(h.valid.median())} & {f1(h['cov'].median())} & "
                       f"{int(h.bugs.median())} & {f1(h.vph.median())}\\\\")
        # H2: coverage FULL vs B2, paired by (bug, seed)
        piv = gen.pivot_table(index=["bug", "seed"], columns="config", values="coverage")
        if {"AISQA-Loop", "B2 Single-shot LLM"} <= set(piv.columns):
            a, b = piv["AISQA-Loop"].dropna(), piv["B2 Single-shot LLM"].dropna()
            idx = a.index.intersection(b.index)
            out.append(f"% H2: diff={a[idx].mean() - b[idx].mean():.2f} pp, Wilcoxon p="
                       f"{st.wilcoxon_paired(a[idx], b[idx]):.4g}, A12={st.a12(a[idx], b[idx]):.3f}")
    return "\n".join(out)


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
