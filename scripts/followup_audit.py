"""Numbers of Sections 4.2 (refit variability), 4.4 (scheduled labels), and 4.5 (Lang-4 receipts).

Reads results/d4j_scheduled/scheduled.jsonl, results/d4j_matched/seed*/risk_scores.jsonl,
results/d4j_lang4_check/seed*/{Lang.jsonl,risk_scores.jsonl}, and results/labels/lang_label_manifest.json.
Paired tests: two-sided Wilcoxon signed-rank on bug-level means over the five seeds (zero differences dropped),
Holm adjustment over the two comparisons with the frozen arm for each metric. Recall@5 is not tested.
Usage: python scripts/followup_audit.py [--root .] [--out followup_summary.json]
"""
import argparse, collections, glob, json, os
import numpy as np
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="followup_summary.json")
a = ap.parse_args(); R = a.root
J = lambda p: [json.loads(l) for l in open(os.path.join(R, p)) if l.strip()]

# ---- scheduled-label experiment
S = J("results/d4j_scheduled/scheduled.jsonl")
d = collections.defaultdict(dict)
for r in S:
    if "auc" in r: d[r["arm"]][(r["seed"], r["bug"])] = (r["auc"], r["ap"], r["recall_at_5"])
seeds = sorted({k[0] for k in d["frozen"]}); bugs = sorted({k[1] for k in d["frozen"]})
lab = {int(k): v for k, v in json.load(open(os.path.join(R, "results/labels/lang_label_manifest.json"))).items()}
dep = {2, 18, 25}; allb = sorted([b for b in range(1, 41) if b not in dep], reverse=True)
warm, ev = allb[:10], allb[10:]
seen = set()
for b in warm: seen |= set(lab[b]["defective"])
rec = set()
for b in ev:                                  # processing order = descending id
    df = set(lab[b]["defective"])
    if b in bugs and df & seen: rec.add(b)
    seen |= df
bl = lambda arm, i, sub: np.array([np.mean([d[arm][(s, b)][i] for s in seeds]) for b in sub])
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(ps) - rank) * ps[i]); adj[i] = min(1, run)
    return adj
out = {"two_class_bugs": len(bugs), "recurring_bugs": sorted(rec), "n_recurring": len(rec), "arms": {}, "paired": {}, "per_seed_auc": {}}
for arm in ("frozen", "pos_only", "full"):
    m = np.array([bl(arm, i, bugs) for i in range(3)]).mean(1)
    out["arms"][arm] = dict(AUC=round(float(m[0]), 3), AP=round(float(m[1]), 3), recall_at_5=round(float(m[2]), 3))
    out["per_seed_auc"][arm] = [round(float(np.mean([d[arm][(s, b)][0] for b in bugs])), 3) for s in seeds]
for i, name in enumerate(("AUC", "AP", "recall_at_5")):
    f = bl("frozen", i, bugs); ps = {}
    for arm in ("pos_only", "full"):
        x = bl(arm, i, bugs); df = x - f
        p = wilcoxon(x, f).pvalue if np.any(np.abs(df) > 1e-12) else float("nan")
        ps[arm] = dict(mean_diff=round(float(df.mean()), 4), up=int((df > 1e-12).sum()), down=int((df < -1e-12).sum()),
                       tie=int((np.abs(df) <= 1e-12).sum()), p_raw=float(p))
    if name != "recall_at_5":
        adj = holm([ps["pos_only"]["p_raw"], ps["full"]["p_raw"]])
        ps["pos_only"]["p_holm"], ps["full"]["p_holm"] = float(adj[0]), float(adj[1])
    out["paired"][name] = ps
out["recurrence_split"] = {}
for gname, sub in (("recurring", sorted(rec)), ("other", [b for b in bugs if b not in rec])):
    g = {}
    for i, name in enumerate(("AUC", "AP")):
        f = bl("frozen", i, sub)
        for arm in ("pos_only", "full"):
            x = bl(arm, i, sub); g[f"{name}_{arm}"] = dict(n=len(sub), mean_diff=round(float((x - f).mean()), 4), p_raw=float(wilcoxon(x, f).pvalue))
    out["recurrence_split"][gname] = g

# ---- refit variability: frozen (scheduled script) versus archived B5 (matched run)
B5 = {}
for f in glob.glob(os.path.join(R, "results/d4j_matched/seed*/risk_scores.jsonl")):
    for r in J(os.path.relpath(f, R)):
        if r["config"].startswith("B5"): B5[(r["seed"], r["bug"])] = r["risk"]
from sklearn.metrics import roc_auc_score, average_precision_score
def b5_metrics(seed):
    aucs, aps = [], []
    for b in bugs:
        y = lab[b]["defective"]; s = B5[(seed, b)]; ms = list(s)
        yy = np.array([m in y for m in ms]); pp = np.array([s[m] for m in ms])
        aucs.append(roc_auc_score(yy, pp)); aps.append(average_precision_score(yy, pp))
    return np.mean(aucs), np.mean(aps)
rv = {"archived_B5_auc_per_seed": [], "frozen_auc_per_seed": out["per_seed_auc"]["frozen"]}
for s in seeds: rv["archived_B5_auc_per_seed"].append(round(float(b5_metrics(s)[0]), 3))
rv["archived_B5_auc_mean"] = round(float(np.mean(rv["archived_B5_auc_per_seed"])), 3)
rv["frozen_auc_mean"] = out["arms"]["frozen"]["AUC"]
L = {}
for f in glob.glob(os.path.join(R, "results/d4j_lang4_check/seed*/risk_scores.jsonl")):
    for r in J(os.path.relpath(f, R)):
        if r["config"].startswith("B5"): L[(r["seed"], r["bug"])] = r["risk"]
rv["lang4_B5_max_abs_score_diff_vs_archive"] = {str(s): round(float(max(abs(L[(s, 4)][m] - B5[(s, 4)][m]) for m in L[(s, 4)])), 4) for s in seeds}
out["refit_variability"] = rv

# ---- Lang-4 receipts
rows = []
for f in sorted(glob.glob(os.path.join(R, "results/d4j_lang4_check/seed*/Lang.jsonl"))): rows += J(os.path.relpath(f, R))
rq2 = [r for r in rows if r["rq"] == "RQ2"]
st = collections.Counter(c["status"] for r in rq2 for c in r.get("coverage_receipts", []))
out["lang4_receipts"] = dict(records=len(rq2), by_status=dict(st), code_hash=sorted({r["code_hash"] for r in rows}),
                             coverage={f'{r["config"]}|seed{r["seed"]}': round(r["coverage"], 2) for r in rq2})
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
