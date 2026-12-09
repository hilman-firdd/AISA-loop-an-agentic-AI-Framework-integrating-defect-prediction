"""Sensitivity check for Table 4 (reviewer report M7).

The released metric DPA oversamples the outer training fold and then lets MLPClassifier(early_stopping=True)
draw its internal validation set from the oversampled data, so duplicated minority rows can sit on both
sides of the stopping split. This variant uses the same outer folds (RepeatedStratifiedKFold 10x10, seed 42)
and model settings, but:
  1. splits the outer training fold into an inner fit set (90%) and an inner validation set (10%),
     stratified, before any resampling; the validation set keeps the original prevalence;
  2. fits the log transform and scaler and oversamples on the inner fit set only;
  3. trains the MLP epoch by epoch and stops on the inner validation log loss (patience 15, max 300),
     keeping the best weights.
Outer test folds are untouched. Prints the mean over folds per dataset next to the archived Table 4 rows.
Usage: python scripts/nasa_clean_inner_split.py [--root .] [--out nasa_clean.csv]
"""
import argparse, copy, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="nasa_clean.csv")
    a = ap.parse_args()
    sys.path.insert(0, a.root)
    from aisqa.data.promise import load_arff
    from aisqa.dpa.metric_dpa import oversample, _log1p_nonneg
    from aisqa.metrics import classification_metrics
    rows = []
    for name in ["JM1", "KC1", "PC1"]:
        ds = load_arff(os.path.join(a.root, "data/nasa_mdp_Dpp", f"{name}.arff"))
        cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=42)
        for fold, (tr, te) in enumerate(cv.split(ds.X, ds.y)):
            seed = 42 + fold
            Xf, Xv, yf, yv = train_test_split(ds.X[tr], ds.y[tr], test_size=0.1, stratify=ds.y[tr], random_state=seed)
            Xo, yo = oversample(np.asarray(Xf), np.asarray(yf), np.random.default_rng(seed))
            sc = StandardScaler().fit(_log1p_nonneg(Xo))
            T = lambda X: sc.transform(_log1p_nonneg(X))
            Xo_t, Xv_t = T(Xo), T(Xv)
            mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, random_state=seed)
            rng = np.random.default_rng(seed); best, best_loss, wait = None, np.inf, 0
            for epoch in range(300):
                idx = rng.permutation(len(yo))
                mlp.partial_fit(Xo_t[idx], yo[idx], classes=np.array([0, 1]))
                loss = log_loss(yv, mlp.predict_proba(Xv_t)[:, 1], labels=[0, 1])
                if loss < best_loss - 1e-4:
                    best, best_loss, wait = copy.deepcopy(mlp), loss, 0
                else:
                    wait += 1
                    if wait >= 15: break
            score = best.predict_proba(T(ds.X[te]))[:, 1]
            rows.append({"dataset": name, "fold": fold, **classification_metrics(ds.y[te], (score >= 0.5).astype(int), score)})
        print(name, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    for name, g in df.groupby("dataset"):
        old = pd.read_csv(os.path.join(a.root, f"results/rq1/folds_{name}.csv"))
        old = old[old.model == "DPA metric variant"]
        print(name, "clean:", {m: round(g[m].mean(), 3) for m in ["accuracy", "recall", "fpr", "mcc", "auc"]},
              "| archived:", {m: round(old[m].mean(), 3) for m in ["accuracy", "recall", "fpr", "mcc", "auc"]})

if __name__ == "__main__":
    main()
