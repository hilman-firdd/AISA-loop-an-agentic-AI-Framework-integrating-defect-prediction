"""Regenerate the Defects4J tables and statistics of the manuscript (Tables 5-6, Sec. 4.1-4.2).

    python experiments/analyze_d4j.py --results results/d4j --out results/d4j_analysis

Conventions (identical to the manuscript, Sec. 3.8):
  * unit of analysis = bug: every metric is first averaged over the seeds, then the per-bug
    values of two configurations are compared in pairs (signed-rank test, zeros dropped by scipy);
  * Holm family = the comparisons of AISQA-Loop (FULL) with the reference arms of the same
    table: B5, A1, A2 for prediction; B2, B3, A1, A2 for generation; raw AND adjusted p reported;
  * A12 is MARGINAL (all pairs of per-bug scores), not the share of matched bugs; the
    win/loss/tie counts are the matched summary;
  * tables: mean (SD over seeds) of the per-seed mean over bugs;
  * undefined AUC (single-class bug) is NaN and dropped; recall/FPR/MCC use the code's
    zero convention (see aisqa/metrics.py).
Also writes: H2 sensitivity (median, leave-one-out), A1-vs-B5 control (both offline DPAs,
fitted separately), exposure counts (retrain steps, tokens, calls, wall time).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import read_jsonl
from aisqa import stats as st

FULL = "AISQA-Loop"
PRED = ["B5 Offline DPA", "A1 Without online update", "A2 Without execution feedback"]
GEN = ["B2 Single-shot LLM", "B3 Multi-agent without RL", "A1 Without online update",
       "A2 Without execution feedback"]


def per_bug(df, m):
    return df.groupby(["config", "bug"])[m].mean().unstack(0)


def compare(piv, metric, ref, others):
    rows, raw = [], {}
    for o in others:
        d = (piv[ref] - piv[o]).dropna()
        a, b = piv[ref][d.index], piv[o][d.index]
        raw[o] = st.wilcoxon_paired(a, b)
        rows.append(dict(metric=metric, ref=ref, other=o, n=len(d), mean_ref=a.mean(), mean_other=b.mean(),
                         mean_diff=d.mean(), median_diff=d.median(), p_raw=raw[o],
                         wins=int((d > 1e-9).sum()), losses=int((d < -1e-9).sum()),
                         ties=int((d.abs() <= 1e-9).sum()), a12_marginal=st.a12(a, b)))
    adj = st.holm(raw)
    for r in rows:
        r["p_holm"] = adj[r["other"]]
    return rows


def seed_table(df, cols):
    s = df.groupby(["config", "seed"])[cols].mean()
    return s.groupby("config").agg(["mean", "std"])


def main(argv=None, quiet=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/d4j")
    ap.add_argument("--out", default="results/d4j_analysis")
    ap.add_argument("--project", default="Lang")
    a = ap.parse_args(argv)
    recs = read_jsonl(Path(a.results) / f"{a.project}.jsonl")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame([r for r in recs if r["rq"] == "RQ1b"])
    gen = pd.DataFrame([r for r in recs if r["rq"] == "RQ2"])
    gen["valid_per_hour"] = gen.apply(lambda r: sum(o != "invalid" for o in r["outcomes"])
                                      / max(r["wall_time_s"] / 3600, 1e-9), axis=1)
    gen["detected"] = gen.defect_detected.astype(float)

    rows = []
    for m in ["accuracy", "recall", "fpr", "mcc", "auc"]:
        rows += compare(per_bug(pred, m), m, FULL, PRED)
    for m in ["valid_ratio", "coverage"]:
        rows += compare(per_bug(gen, m), m, FULL, GEN)
    tests = pd.DataFrame(rows)
    tests.to_csv(out / "stat_tests.csv", index=False)

    # ---- Table 5 / Table 6 (LaTeX rows)
    t5 = seed_table(pred, ["accuracy", "recall", "fpr", "mcc", "auc"])
    lines = ["% Table 5: mean (SD over seeds)"]
    for cfg in ["B5 Offline DPA", "A1 Without online update", "A2 Without execution feedback", FULL]:
        h = t5.loc[cfg]
        cells = [f"{h[(c, 'mean')]:.3f} ({h[(c, 'std')]:.3f})".replace("-", "$-$")
                 for c in ["accuracy", "recall", "fpr", "mcc", "auc"]]
        lines.append(f"{cfg} & " + " & ".join(cells) + "\\\\")
    per_seed_bugs = gen.groupby(["config", "seed"]).agg(valid=("valid_ratio", "mean"), cov=("coverage", "mean"),
                                                         bugs=("detected", "sum"), vph=("valid_per_hour", "mean"))
    t6 = per_seed_bugs.groupby("config").agg(["mean", "std"])
    lines.append("% Table 6: mean (SD over seeds)")
    for cfg in ["B2 Single-shot LLM", "B3 Multi-agent without RL", "A1 Without online update",
                "A2 Without execution feedback", FULL]:
        h = t6.loc[cfg]
        lines.append(f"{cfg} & " + " & ".join(f"{h[(c, 'mean')]:.1f} ({h[(c, 'std')]:.1f})"
                                              for c in ["valid", "cov", "bugs", "vph"]) + "\\\\")
    (out / "tables_d4j.tex").write_text("\n".join(lines) + "\n")

    # ---- H2 sensitivity
    c = per_bug(gen, "coverage")
    d = (c[FULL] - c["B2 Single-shot LLM"]).dropna()
    h2 = dict(n=len(d), mean=d.mean(), median=d.median(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
              top3=d.sort_values().tail(3).round(2).to_dict(),
              mean_without_max=d.drop(d.idxmax()).mean(), p_holm=float(
                  tests[(tests.metric == "coverage") & (tests.other == "B2 Single-shot LLM")].p_holm.iloc[0]),
              bootstrap95=[float(x) for x in np.percentile(
                  [d.sample(len(d), replace=True, random_state=i).mean() for i in range(5000)], [2.5, 97.5])])

    # ---- control: A1 and B5 are both offline DPAs fitted on the same warm-up data but separately
    ctrl = compare(per_bug(pred, "auc"), "auc", "A1 Without online update", ["B5 Offline DPA"]) + \
        compare(per_bug(pred, "accuracy"), "accuracy", "A1 Without online update", ["B5 Offline DPA"])

    # ---- exposure
    full = gen[gen.config == FULL]
    exp = dict(
        retrain_steps_full=int(full.action_freq.apply(lambda x: x["retrain"]).sum()),
        total_steps_full=int(full.action_freq.apply(lambda x: sum(x.values())).sum()),
        detections_full=int(full.defect_detected.sum()), runs_full=len(full),
        calls=gen.groupby("config").llm_calls.sum().to_dict(),
        tokens_rel_to_B2=(lambda s: (s / s["B2 Single-shot LLM"]).round(2).to_dict())(
            gen.groupby("config").llm_usage.apply(lambda u: sum(x["prompt_tokens"] + x["completion_tokens"] for x in u))),
        summed_cycle_hours=(gen.groupby("config").wall_time_s.sum() / 3600).round(2).to_dict(),
        auc_defined_bugs=int(per_bug(pred, "auc")[FULL].notna().sum()),
        flaky_total=int(sum(o == "flaky" for l in gen.outcomes for o in l)),
        constant_prediction_series=int(((pred.groupby(["config", "seed"])[["recall", "fpr"]].mean().round(3)
                                         .apply(lambda r: (r.recall == 0 and r.fpr == 0) or
                                                (r.recall > 0.95 and r.fpr > 0.85), axis=1)).sum())))
    summary = dict(H2=h2, control_A1_vs_B5=ctrl, exposure=exp)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if not quiet:
        pd.set_option("display.width", 200)
        print(tests.round(4).to_string(index=False))
        print(json.dumps(summary, indent=2, default=float))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
