"""Archive audit for the AISQA-Loop manuscript (reviewer report C1, M2, M3, M4, M5, M6).

Reads only archived files; no Defects4J or LLM needed:
  results/d4j_combined/Lang.jsonl             pooled cycle and prediction records (1,215)
  results/d4j_matched/seed*/risk_scores.jsonl  pre-cycle method risk scores of B5, A1, A2, FULL

Usage:  python scripts/audit_archive.py [--root .] [--out audit_out]
Writes audit_out/audit_summary.json and prints the same numbers.
"""
import argparse, glob, json, os, statistics as st
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

FULL, A1, A2, B5 = "AISQA-Loop", "A1 Without online update", "A2 Without execution feedback", "B5 Offline DPA"
B2, B3 = "B2 Single-shot LLM", "B3 Multi-agent without RL"
# order in which arms ran inside one container for one bug and seed (same checkout)
ORDER_MATCHED = [A1, A2, FULL]          # results/d4j_matched (B5 only scores, runs no tests)
ORDER_OLD = [B2, B3, A1, A2, FULL]      # results/d4j (only B2 and B3 are used)
TOL = 1e-6


def load(root):
    recs = [json.loads(l) for l in open(os.path.join(root, "results/d4j_combined/Lang.jsonl")) if l.strip()]
    scores = {}
    for f in sorted(glob.glob(os.path.join(root, "results/d4j_matched/seed*/risk_scores.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                scores[(r["config"], r["bug"], r["seed"])] = r["risk"]   # last row per key wins
    return recs, scores


def ranking(risk):
    return [m for m, _ in sorted(risk.items(), key=lambda kv: (-round(kv[1], 6), kv[0]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="audit_out")
    a = ap.parse_args()
    recs, scores = load(a.root)
    rq2 = {(r["config"], r["bug"], r["seed"]): r for r in recs if r["rq"] == "RQ2"}
    rq1 = {(r["config"], r["bug"], r["seed"]): r for r in recs if r["rq"] == "RQ1b"}
    bugs = sorted({k[1] for k in rq2}, reverse=True)
    seeds = sorted({k[2] for k in rq2})
    out = {}

    # ---- M2: per-seed B5 prediction (AUC over two-class bugs; others over all 27 bugs)
    per_seed = {}
    for s in seeds:
        rs = [rq1[(B5, b, s)] for b in bugs]
        auc = [r["auc"] for r in rs if r.get("auc") is not None and r["auc"] == r["auc"]]
        per_seed[s] = {"auc_mean_23": round(float(np.mean(auc)), 3),
                       "accuracy": round(float(np.mean([r["accuracy"] for r in rs])), 3),
                       "recall": round(float(np.mean([r["recall"] for r in rs])), 3),
                       "fpr": round(float(np.mean([r["fpr"] for r in rs])), 3),
                       "all_methods_negative_at_0.5": all(max(scores[(B5, b, s)].values()) < 0.5 for b in bugs)}
    out["M2_B5_per_seed"] = per_seed
    two_class = [b for b in bugs if all(rq1[(B5, b, s)].get("auc") is not None and rq1[(B5, b, s)]["auc"] == rq1[(B5, b, s)]["auc"] for s in seeds)]
    out["M5_B5_fpr_two_class_bugs"] = round(float(np.mean([np.mean([rq1[(B5, b, s)]["fpr"] for s in seeds]) for b in two_class])), 3)
    out["M5_B5_fpr_all_bugs"] = round(float(np.mean([np.mean([rq1[(B5, b, s)]["fpr"] for s in seeds]) for b in bugs])), 3)
    out["M2_score_range_gt_1e-6"] = sum((max(v.values()) - min(v.values())) > 1e-6 for (c, b, s), v in scores.items() if c == B5 and len(v) > 1)
    out["M2_B5_vectors_multi_candidate"] = sum(1 for (c, b, s), v in scores.items() if c == B5 and len(v) > 1)

    # ---- M3: exposure and ranking changes against B5
    exp = {}
    for arm in (A1, A2, FULL):
        changed, top1, top5 = 0, 0, 0
        for b in bugs:
            for s in seeds:
                x, y = scores[(arm, b, s)], scores[(B5, b, s)]
                if max(abs(x[m] - y[m]) for m in x) > TOL:
                    changed += 1
                    rx, ry = ranking(x), ranking(y)
                    top1 += rx[0] != ry[0]
                    top5 += set(rx[:5]) != set(ry[:5])
        retr = sum(rq2[(arm, b, s)]["action_freq"].get("retrain", 0) for b in bugs for s in seeds)
        det = [(b, s, rq2[(arm, b, s)]["detection_step"]) for b in bugs for s in seeds if rq2[(arm, b, s)]["defect_detected"]]
        exp[arm] = {"cycles_scores_changed": changed, "top1_changed": top1, "top5_set_changed": top5,
                    "retrain_actions": retr, "detection_cycles": len(det),
                    "retrain_available_slots_max": sum(30 - st_ for _, _, st_ in det)}
    out["M3_exposure"] = exp
    out["M4_methods_per_bug_max"] = max(len(v) for v in scores.values())
    out["M4_bugs_at_400_cap"] = sorted({b for (c, b, s), v in scores.items() if len(v) >= 400})

    # ---- C1: which cycles could have read a coverage report left by an earlier arm
    def has_report(cfg, b, s):          # coverage is collected only for passing and failing tests
        return any(o in ("passing", "failing") for o in rq2[(cfg, b, s)]["outcomes"])
    cov = {k: r["coverage"] for k, r in rq2.items()}
    contam = {}
    for order in (ORDER_MATCHED, ORDER_OLD):
        for i, arm in enumerate(order):
            if not any((arm, b, s) in rq2 and rq2[(arm, b, s)].get("matched_warmup") == (order is ORDER_MATCHED) or
                       (order is ORDER_OLD and arm in (B2, B3)) for b in bugs for s in seeds):
                continue
            if order is ORDER_OLD and arm not in (B2, B3):
                continue
            n_poss, n_eq, bound = 0, 0, {}
            for b in bugs:
                for s in seeds:
                    prev = [p for p in order[:i] if (p, b, s) in rq2 and has_report(p, b, s)]
                    if order is ORDER_OLD:
                        prev = [p for p in prev if p in (B2, B3)]
                    if prev:
                        n_poss += 1
                        last = prev[-1]
                        n_eq += abs(cov[(arm, b, s)] - cov[(last, b, s)]) < 1e-9
                        bound[(b, s)] = cov[(last, b, s)]
            contam[arm] = {"cycles": len(bugs) * len(seeds), "contamination_possible": n_poss,
                           "coverage_equal_to_previous_arm": n_eq}
            if arm == FULL:
                full_bound = bound
    out["C1_contamination"] = contam

    def bug_mean(arm, adj=None):
        return {b: float(np.mean([max(0.0, cov[(arm, b, s)] - (adj or {}).get((b, s), 0.0)) for s in seeds])) for b in bugs}
    f, f_low, b2 = bug_mean(FULL), bug_mean(FULL, full_bound), bug_mean(B2)
    d = np.array([f[b] - b2[b] for b in bugs]); dl = np.array([f_low[b] - b2[b] for b in bugs])
    out["C1_H2_reported"] = {"mean": round(float(d.mean()), 2), "median": round(float(np.median(d)), 2)}
    # bound is uninformative when most cycles are exposed; kept for transparency
    out["C1_H2_worst_case_full_minus_previous_arm"] = {"mean": round(float(dl.mean()), 2), "median": round(float(np.median(dl)), 2)}
    a1 = bug_mean(A1); dc = np.array([a1[b] - b2[b] for b in bugs])
    out["C1_clean_A1_minus_B2"] = {"mean": round(float(dc.mean()), 2), "median": round(float(np.median(dc)), 2),
                                   "higher": int((dc > 0).sum()), "lower": int((dc < 0).sum()),
                                   "wilcoxon_raw_p": round(float(wilcoxon(dc).pvalue), 3),
                                   "mean_without_Lang4": round(float(np.delete(dc, bugs.index(4)).mean()), 2)}
    out["C1_Lang4"] = {s: {"FULL": round(cov[(FULL, 4, s)], 2), "A1": round(cov[(A1, 4, s)], 2), "A2": round(cov[(A2, 4, s)], 2),
                           "A1_report": has_report(A1, 4, s), "A2_report": has_report(A2, 4, s), "B2": round(cov[(B2, 4, s)], 2)}
                       for s in seeds}

    # ---- M5: H2 per seed, leave-one-bug-out, A2 contrast
    out["M5_H2_per_seed"] = {s: round(float(np.mean([cov[(FULL, b, s)] - cov[(B2, b, s)] for b in bugs])), 2) for s in seeds}
    lobo = [float(np.delete(d, i).mean()) for i in range(len(d))]
    out["M5_H2_leave_one_bug_out"] = {"min": round(min(lobo), 2), "max": round(max(lobo), 2),
                                      "dropped_bug_for_min": bugs[int(np.argmin(lobo))]}
    a2 = bug_mean(A2)
    da = np.array([f[b] - a2[b] for b in bugs])
    out["M5_FULL_minus_A2"] = {"mean": round(float(da.mean()), 2), "median": round(float(np.median(da)), 2),
                               "mean_without_Lang4": round(float(np.delete(da, bugs.index(4)).mean()), 2)}

    # ---- M6: detection endpoints
    ep = {}
    for arm in (B2, B3, A1, A2, FULL):
        rs = [rq2[(arm, b, s)] for b in bugs for s in seeds]
        ep[arm] = {"attempts": sum(len(r["outcomes"]) for r in rs),
                   "non_invalid_attempts": sum(sum(o != "invalid" for o in r["outcomes"]) for r in rs),
                   "detection_cycles": sum(r["defect_detected"] for r in rs),
                   "unique_bugs": sorted({r["bug"] for r in rs if r["defect_detected"]})}
    out["M6_endpoints"] = ep

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "audit_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
