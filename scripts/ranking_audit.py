"""Ranking quality of the pre-cycle risk scores (reviewer report M2, M4).

Needs results/d4j_matched/seed*/risk_scores.jsonl and the label manifest
results/labels/lang_label_manifest.json (rebuilt from Defects4J v3.0.1 patches and commons-lang git;
see scripts/rebuild_labels.py). Prints average precision (AP) and recall@5 for each predictor arm,
the expectation of a random ranking, and a method-size ranker (longer methods first).
Ties: scores rounded to 6 decimals, then method id. Only the 23 bugs with both classes are used.
Usage: python scripts/ranking_audit.py [--root .]
"""
import argparse, glob, json, os
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ARMS = {"B5 Offline DPA (= A1)": "B5 Offline DPA", "A2": "A2 Without execution feedback", "AISQA-Loop": "AISQA-Loop"}
K = 5

def rank(d):
    return [m for m, _ in sorted(d.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); a = ap.parse_args()
    lab = {int(k): v for k, v in json.load(open(os.path.join(a.root, "results/labels/lang_label_manifest.json"))).items()}
    sc = {}
    for f in sorted(glob.glob(os.path.join(a.root, "results/d4j_matched/seed*/risk_scores.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l); sc[(r["config"], r["bug"], r["seed"])] = r["risk"]
    bugs = sorted({b for (_, b, _) in sc}, reverse=True); seeds = sorted({s for (_, _, s) in sc})
    two = [b for b in bugs if 0 < len(lab[b]["defective"]) < len(lab[b]["methods"])]
    res = {"bugs_two_class": len(two), "prevalence_mean": round(float(np.mean([len(lab[b]["defective"]) / len(lab[b]["methods"]) for b in two])), 3)}
    def metrics(score_of):
        aps, r5, aucs = [], [], []
        for b in two:
            y = {m: m in lab[b]["defective"] for m in lab[b]["methods"]}
            s = score_of(b)
            ms = list(s); yy = np.array([y[m] for m in ms]); pp = np.array([s[m] for m in ms])
            aps.append(average_precision_score(yy, pp)); aucs.append(roc_auc_score(yy, pp))
            top = rank(s)[:K]; r5.append(sum(y[m] for m in top) / yy.sum())
        return np.array(aps), np.array(r5), np.array(aucs)
    out = {}
    for name, cfg in ARMS.items():
        per_seed = [metrics(lambda b, s=s: sc[(cfg, b, s)]) for s in seeds]
        ap_bug = np.mean([p[0] for p in per_seed], axis=0); r5_bug = np.mean([p[1] for p in per_seed], axis=0)
        out[name] = {"AP": round(float(ap_bug.mean()), 3), "recall@5": round(float(r5_bug.mean()), 3),
                     "AP_per_seed": [round(float(p[0].mean()), 3) for p in per_seed],
                     "recall@5_per_seed": [round(float(p[1].mean()), 3) for p in per_seed]}
    # random ranking: E[AP] ~ prevalence is approximate; use exact E[recall@k] = k/n and simulate AP
    rng = np.random.default_rng(0); ap_r, r5_r = [], []
    for b in two:
        n = len(lab[b]["methods"]); pos = len(lab[b]["defective"]); y = np.r_[np.ones(pos), np.zeros(n - pos)]
        ap_r.append(np.mean([average_precision_score(y, rng.random(n)) for _ in range(2000)]))
        r5_r.append(min(K, n) / n)
    out["Random ranking (expected)"] = {"AP": round(float(np.mean(ap_r)), 3), "recall@5": round(float(np.mean(r5_r)), 3)}
    size = metrics(lambda b: {m: float(lab[b]["method_lines"][m]) for m in lab[b]["methods"]})
    out["Method-size ranker"] = {"AP": round(float(size[0].mean()), 3), "recall@5": round(float(size[1].mean()), 3),
                                 "AUC": round(float(size[2].mean()), 3)}
    res["ranking"] = out
    prov = {}
    for b in bugs:
        for p in lab[b]["defective"].values(): prov[p] = prov.get(p, 0) + 1
    res["label_provenance_evaluated_bugs"] = prov
    res["defective_methods_evaluated_bugs"] = sum(len(lab[b]["defective"]) for b in bugs)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
