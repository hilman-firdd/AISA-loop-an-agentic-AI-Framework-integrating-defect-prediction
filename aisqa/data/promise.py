"""Loader for the NASA MDP / PROMISE defect datasets (ARFF).

The recommended input is the cleaned D'' version of Shepperd et al. (2013),
mirrored at https://github.com/klainfo/NASADefectDataset (CleanedData/MDP/D'').
An extra safety cleaning step (duplicates and inconsistent rows) is applied
so that the loader also works with the original files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

_POSITIVE = {"Y", "YES", "TRUE", "T", "1", "DEFECTIVE", "BUGGY"}


@dataclass
class DefectDataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    n_raw: int
    n_duplicates_removed: int
    n_inconsistent_removed: int

    @property
    def defect_rate(self) -> float:
        return float(self.y.mean())

    def summary(self) -> dict:
        return {
            "dataset": self.name,
            "modules_raw": self.n_raw,
            "duplicates_removed": self.n_duplicates_removed,
            "inconsistent_removed": self.n_inconsistent_removed,
            "modules": int(len(self.y)),
            "features": int(self.X.shape[1]),
            "defective": int(self.y.sum()),
            "defect_rate_pct": round(100 * self.defect_rate, 2),
        }


def _to_label(v) -> int:
    if isinstance(v, bytes):
        v = v.decode()
    s = str(v).strip().upper()
    if s in _POSITIVE:
        return 1
    try:  # numeric bug counts
        return int(float(s) > 0)
    except ValueError:
        return 0


def load_arff(path: str | Path, name: str | None = None) -> DefectDataset:
    path = Path(path)
    data, _meta = arff.loadarff(str(path))
    df = pd.DataFrame(data)
    label_col = df.columns[-1]
    y = df[label_col].map(_to_label).astype(int)
    X = df.drop(columns=[label_col])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.fillna(X.median(numeric_only=True))
    n_raw = len(X)

    full = X.copy()
    full["__y"] = y.values
    # 1) exact duplicates (features + label)
    before = len(full)
    full = full.drop_duplicates()
    n_dup = before - len(full)
    # 2) inconsistent rows: identical features, different labels -> drop all
    feat_cols = [c for c in full.columns if c != "__y"]
    nlab = full.groupby(feat_cols, dropna=False)["__y"].transform("nunique")
    n_inc = int((nlab > 1).sum())
    full = full[nlab == 1]

    return DefectDataset(
        name=name or path.stem,
        X=full[feat_cols].to_numpy(dtype=float),
        y=full["__y"].to_numpy(dtype=int),
        feature_names=feat_cols,
        n_raw=n_raw,
        n_duplicates_removed=int(n_dup),
        n_inconsistent_removed=n_inc,
    )
