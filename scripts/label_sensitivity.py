"""Label-rule sensitivity for the ranking results (Table 7, built on Table 6) and the scheduled-label experiment (Table 8).

The manifest gives each defective method a provenance: direct_change (a changed line lies inside the method),
insertion_only (the fix only inserts lines at a point inside the method), adjacent_margin_only (the nearest changed
line is within one line of the method). Two stricter rules are applied to the evaluation labels only:
  S1  methods labeled by insertion_only or adjacent_margin_only are removed from the candidate set of their bug
      (their label is uncertain); a bug stays if it keeps at least one direct_change defective method and one
      non-defective method;
  S2  bugs with any insertion_only or adjacent_margin_only defective method are dropped.
S1 needs method-level scores (archived for B5, A2, AISQA-Loop). S2 only needs per-bug values, so it also covers the
scheduled-label arms, whose scores were not stored. Ties: scores rounded to 6 decimals, then method id.
Usage: python scripts/label_sensitivity.py [--root .] [--out label_sensitivity.json]
"""
import argparse, glob, json, os
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="label_sensitivity.json")
a = ap.parse_args(); R = a.root; K = 5
lab = {int(k): v for k, v in json.load(open(os.path.join(R, "results/labels/lang_label_manifest.json"))).items()}
sc = {}
for f in sorted(glob.glob(os.path.join(R, "results/d4j_matched/seed*/risk_scores.jsonl"))):
    for l in open(f):
        if l.strip():
            r = json.loads(l); sc[(r["config"], r["bug"], r["seed"])] = r["risk"]
bugs = sorted({b for (_, b, _) in sc}, reverse=True); seeds = sorted({s for (_, _, s) in sc})
ARM = {"Shared DPA (B5 = A1)": "B5 Offline DPA", "A2": "A2 Without execution feedback", "AISQA-Loop": "AISQA-Loop"}
rank = lambda d: [m for m, _ in sorted(d.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))]

def view(b, rule):
    """candidate methods and defective set of bug b under a rule; None if the bug is not eligible."""
    L = lab[b]; d = L["defective"]; ms = list(L["methods"])
    if rule == "original":
        D = set(d)
    elif rule == "S1":
        amb = {m for m, p in d.items() if p != "direct_change"}
        ms = [m for m in ms if m not in amb]; D = {m for m, p in d.items() if p == "direct_change"}
    elif rule == "S2":
        if any(p != "direct_change" for p in d.values()): return None
        D = set(d)
    if 0 < len(D) < len(ms) and D <= set(ms): return ms, D
    return None

def metrics(score_of, rule):
    aps, r5, aucs, used = [], [], [], []
    for b in bugs:
        v = view(b, rule)
        if v is None: continue
        ms, D = v; s = score_of(b, ms)
        yy = np.array([m in D for m in ms]); pp = np.array([s[m] for m in ms])
        aps.append(average_precision_score(yy, pp)); aucs.append(roc_auc_score(yy, pp))
        r5.append(sum(m in D for m in rank(s)[:K]) / yy.sum()); used.append(b)
    return np.array(aps), np.array(r5), np.array(aucs), used

out = {}
for rule in ("original", "S1", "S2"):
    el = [b for b in bugs if view(b, rule) is not None]
    res = {"eligible_bugs": len(el), "bugs": el,
           "defective_methods": sum(len(view(b, rule)[1]) for b in el)}
    for name, cfg in ARM.items():
        per = [metrics(lambda b, ms, s=s: {m: sc[(cfg, b, s)][m] for m in ms if m in sc[(cfg, b, s)]}, rule) for s in seeds]
        res[name] = {"AUC": round(float(np.mean([p[2] for p in per], axis=0).mean()), 3),
                     "AP": round(float(np.mean([p[0] for p in per], axis=0).mean()), 3),
                     "recall@5": round(float(np.mean([p[1] for p in per], axis=0).mean()), 3)}
    sz = metrics(lambda b, ms: {m: float(lab[b]["method_lines"][m]) for m in ms}, rule)
    res["Method-size ranker"] = {"AUC": round(float(sz[2].mean()), 3), "AP": round(float(sz[0].mean()), 3), "recall@5": round(float(sz[1].mean()), 3)}
    rng = np.random.default_rng(0); apr, r5r = [], []
    for b in el:
        ms, D = view(b, rule); n = len(ms); y = np.r_[np.ones(len(D)), np.zeros(n - len(D))]
        apr.append(np.mean([average_precision_score(y, rng.random(n)) for _ in range(2000)])); r5r.append(min(K, n) / n)
    res["Random (expected)"] = {"AUC": 0.5, "AP": round(float(np.mean(apr)), 3), "recall@5": round(float(np.mean(r5r)), 3)}
    out[rule] = res

# S2 for the scheduled-label arms (per-bug values only)
S = [json.loads(l) for l in open(os.path.join(R, "results/d4j_scheduled/scheduled.jsonl"))]
sch = {}
for rule in ("original", "S2"):
    el = {b for b in bugs if view(b, rule) is not None}
    g = {}
    for arm in ("frozen", "pos_only", "full"):
        vals = [[r["auc"], r["ap"], r["recall_at_5"]] for r in S if r["arm"] == arm and "auc" in r and r["bug"] in el]
        bm = {b: np.mean([[r["auc"], r["ap"], r["recall_at_5"]] for r in S if r["arm"] == arm and r["bug"] == b and "auc" in r], axis=0) for b in el}
        m = np.mean(list(bm.values()), axis=0)
        g[arm] = {"AUC": round(float(m[0]), 3), "AP": round(float(m[1]), 3), "recall@5": round(float(m[2]), 3)}
    g["n_bugs"] = len(el)
    sch[rule] = g
out["scheduled"] = sch

# FPR denominators for the note under Table 5
rows = []
for f in sorted(glob.glob(os.path.join(R, "results/d4j_combined/Lang.jsonl"))):
    rows += [json.loads(l) for l in open(f) if l.strip()]
b5 = [r for r in rows if r.get("rq") == "RQ1b" and str(r.get("config", "")).startswith("B5")]
ev = sorted({r["bug"] for r in b5})
neg = {b: len(lab[b]["methods"]) - len(lab[b]["defective"]) for b in ev}
def mean_fpr(sub): return round(float(np.mean([np.mean([r["fpr"] for r in b5 if r["bug"] == b]) for b in sub])), 3)
out["fpr_B5"] = {"all_27_bugs_undefined_as_zero": mean_fpr(ev),
                 "bugs_with_a_non_defective_method": [mean_fpr([b for b in ev if neg[b] > 0]), len([b for b in ev if neg[b] > 0])],
                 "two_class_bugs": [mean_fpr([b for b in ev if neg[b] > 0 and len(lab[b]["defective"]) > 0]), len([b for b in ev if neg[b] > 0 and len(lab[b]["defective"]) > 0])]}
json.dump(out, open(a.out, "w"), indent=1)
for k in ("original", "S1", "S2"):
    print(k, out[k]["eligible_bugs"], "bugs", out[k]["defective_methods"], "defective methods")
    for n in ("Shared DPA (B5 = A1)", "AISQA-Loop", "Method-size ranker", "Random (expected)"): print("  ", n, out[k][n])
print(json.dumps(out["scheduled"])); print(json.dumps(out["fpr_B5"]))
