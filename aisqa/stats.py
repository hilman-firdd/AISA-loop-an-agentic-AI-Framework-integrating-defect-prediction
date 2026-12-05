"""Statistical tests specified in Section 3.8 of the manuscript.

- Wilcoxon signed-rank test (paired) with Holm-Bonferroni correction
- Vargha-Delaney A12 effect size
- Kaplan-Meier estimator and log-rank test for MTTD (right-censored)
- McNemar's exact test for paired detected/escaped outcomes
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilcoxon_paired(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def a12(a, b) -> float:
    """Probability that a value from `a` is larger than one from `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum()
    eq = (a[:, None] == b[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(a) * len(b)))


def a12_magnitude(v: float) -> str:
    d = abs(v - 0.5)
    if d < 0.06:
        return "negligible"
    if d < 0.14:
        return "small"
    if d < 0.21:
        return "medium"
    return "large"


def kaplan_meier(times, observed):
    """Return (event_times, survival) for right-censored data.

    times: time to detection (or censoring time); observed: 1 if detected.
    """
    t = np.asarray(times, float)
    e = np.asarray(observed, int)
    uniq = np.unique(t[e == 1])
    surv, s = [], 1.0
    for u in uniq:
        n_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1.0 - d / n_risk
        surv.append(s)
    return uniq, np.array(surv)


def km_median(times, observed) -> float:
    ts, s = kaplan_meier(times, observed)
    below = np.where(s <= 0.5)[0]
    return float(ts[below[0]]) if len(below) else float("inf")


def logrank(times_a, obs_a, times_b, obs_b) -> float:
    """Two-sample log-rank test p-value."""
    t = np.concatenate([times_a, times_b]).astype(float)
    e = np.concatenate([obs_a, obs_b]).astype(int)
    g = np.concatenate([np.zeros(len(times_a)), np.ones(len(times_b))])
    o_minus_e, var = 0.0, 0.0
    for u in np.unique(t[e == 1]):
        at_risk = t >= u
        n = at_risk.sum()
        n1 = (at_risk & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        o_minus_e += d1 - d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if var == 0:
        return 1.0
    chi2 = o_minus_e ** 2 / var
    return float(stats.chi2.sf(chi2, df=1))


def mcnemar_exact(detected_a, detected_b) -> float:
    a = np.asarray(detected_a, bool)
    b = np.asarray(detected_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)


def cohen_kappa(r1, r2) -> float:
    r1, r2 = np.asarray(r1), np.asarray(r2)
    labels = np.unique(np.concatenate([r1, r2]))
    po = float((r1 == r2).mean())
    pe = sum(float((r1 == l).mean()) * float((r2 == l).mean()) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
