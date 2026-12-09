"""Summarize results/d4j_scheduled/scheduled.jsonl (reviewer M3): mean AUC, AP, recall@5 per arm, per seed and overall,
over the bugs where both classes are present (AUC defined)."""
import collections, json, sys

import numpy as np

recs = [json.loads(l) for l in open(sys.argv[1])]
ARMS = ["frozen", "pos_only", "full"]
two = [r for r in recs if "auc" in r]
bugs = sorted({r["bug"] for r in two}, reverse=True)
seeds = sorted({r["seed"] for r in recs})
print(f"records: {len(recs)}; seeds: {seeds}; two-class bugs: {len(bugs)} {bugs}")
cnt = collections.Counter((r["seed"], r["arm"]) for r in two)
print("two-class records per seed/arm:", dict(sorted(cnt.items())))
print()
print("| Seed | Arm | n bugs | Mean AUC | Mean AP | Mean recall@5 |")
print("|---|---|---|---|---|---|")
for s in seeds + ["all"]:
    for a in ARMS:
        rs = [r for r in two if r["arm"] == a and (s == "all" or r["seed"] == s)]
        if not rs:
            continue
        m = lambda k: np.mean([r[k] for r in rs])
        print(f"| {s} | {a} | {len(rs) if s != 'all' else len(rs) // len(seeds)} | {m('auc'):.4f} | {m('ap'):.4f} | {m('recall_at_5'):.4f} |")
print()
# paired difference vs frozen, over bug x seed
for a in ["pos_only", "full"]:
    d = {}
    for k in ["auc", "ap", "recall_at_5"]:
        fz = {(r["bug"], r["seed"]): r[k] for r in two if r["arm"] == "frozen"}
        xs = [r[k] - fz[(r["bug"], r["seed"])] for r in two if r["arm"] == a and (r["bug"], r["seed"]) in fz]
        d[k] = (np.mean(xs), sum(x > 1e-9 for x in xs), sum(x < -1e-9 for x in xs), len(xs))
    print(f"{a} - frozen: " + "; ".join(f"{k} mean {v[0]:+.4f} (up {v[1]}, down {v[2]}, n {v[3]})" for k, v in d.items()))
