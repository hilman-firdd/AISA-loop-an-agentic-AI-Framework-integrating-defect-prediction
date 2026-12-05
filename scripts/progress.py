"""Progress and INTERIM summary of a running Defects4J experiment (read-only).

    .venv/bin/python scripts/progress.py [results/d4j]

Reads only <out>/seed*/Lang.jsonl and run_manifest.json. The numbers are partial (bugs still
running, seeds at different points) and are NOT the final results; those come from
experiments/make_tables.py once every seed has finished.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/d4j")
man = json.loads((out / "run_manifest.json").read_text())
configs = man["configs"].split()
warm = int(man["warmup"])
n_eval = len(man["bugs_run"].split(",")) - warm
total = n_eval * len(configs)
names = {"B2": "B2 Single-shot LLM", "B3": "B3 Multi-agent without RL", "A1": "A1 Without online update",
         "A2": "A2 Without execution feedback", "FULL": "AISQA-Loop"}

rq2, rq1 = [], []
print(f"Run: {man['project']} bugs {man['bugs_requested']} ({n_eval} eval bugs), configs {configs}, "
      f"seeds {man['seeds']}, budget {man['budget']}, model {man['llm_model']}\n")
print("PROGRESS (completed bug x config cycles)")
for d in sorted(out.glob("seed*")):
    f = d / f"{man['project']}.jsonl"
    recs = [json.loads(l) for l in f.open()] if f.exists() else []
    c = [r for r in recs if r["rq"] == "RQ2"]
    rq2 += c
    rq1 += [r for r in recs if r["rq"] == "RQ1b"]
    bugs_done = len({r["bug"] for r in c if sum(x["bug"] == r["bug"] for x in c) == len(configs)})
    state = "DONE" if (d / ".done").exists() else ("running" if c or (d / "checkpoint.pkl").exists() else "warm-up")
    bar = "#" * int(30 * len(c) / total)
    print(f"  {d.name}: {len(c):3d}/{total} ({100 * len(c) / total:5.1f}%) [{bar:<30}] "
          f"{bugs_done} bugs complete, {state}")
done = len(rq2)
print(f"  overall: {done}/{total * len(list(out.glob('seed*')))} cycles "
      f"({100 * done / max(1, total * len(list(out.glob('seed*')))):.1f}%)\n")

# compare configurations only on (seed, bug) pairs where every configuration has finished
cnt = defaultdict(int)
for r in rq2:
    cnt[(r["seed"], r["bug"])] += 1
complete = {k for k, n in cnt.items() if n == len(configs)}
rq2 = [r for r in rq2 if (r["seed"], r["bug"]) in complete]
rq1 = [r for r in rq1 if (r["seed"], r["bug"]) in complete]
print(f"INTERIM RQ2 per configuration over {len(complete)} complete (seed, bug) pairs "
      f"(mean; NOT final)")
print(f"  {'config':<30}{'cycles':>7}{'valid %':>9}{'cov %':>8}{'detected':>10}{'LLM calls':>10}")
by = defaultdict(list)
for r in rq2:
    by[r["config"]].append(r)
for k in configs:
    v = by.get(names.get(k, k), [])
    if not v:
        continue
    det = sum(bool(r["defect_detected"]) for r in v)
    print(f"  {names.get(k, k):<30}{len(v):>7}{np.mean([r['valid_ratio'] for r in v]):>9.1f}"
          f"{np.mean([r['coverage'] for r in v]):>8.1f}{det:>6}/{len(v):<3}"
          f"{np.mean([r['llm_calls'] for r in v]):>10.1f}")

print("\nINTERIM RQ1b defect prediction, same pairs (mean; NOT final)")
print(f"  {'config':<30}{'n':>4}{'recall':>8}{'FPR':>7}{'MCC':>7}{'AUC':>7}")
by1 = defaultdict(list)
for r in rq1:
    by1[r["config"]].append(r)
for k, v in sorted(by1.items()):
    m = lambda key: np.nanmean([r.get(key, np.nan) for r in v])
    print(f"  {k:<30}{len(v):>4}{m('recall'):>8.3f}{m('fpr'):>7.3f}{m('mcc'):>7.3f}{m('auc'):>7.3f}")

det = sorted({(r["seed"], r["bug"], r["config"]) for r in rq2 if r["defect_detected"]})
print(f"\nDefects detected so far: {len(det)}" + ("".join(f"\n  seed {s} bug {b}: {c}" for s, b, c in det)))
