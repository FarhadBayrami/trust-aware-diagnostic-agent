"""Real data: Breast Cancer Wisconsin (Diagnostic), 569 real cases.

Features are computed from digitised images of fine-needle aspirates (UCI repository,
Street, Wolberg & Mangasarian 1993). scikit-learn ships a copy, so no download is needed.
Label convention here: 1 = malignant, 0 = benign.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_wdbc():
    d = load_breast_cancer(as_frame=True)
    X = d.data.copy()
    y = pd.Series((d.target.values == 0).astype(int), index=X.index, name="malignant")
    return X, y


def iid_split(y, seed):
    """Stratified 60/20/20 split into train / validation / test (all from one population)."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.4, stratify=y.values, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y.values[rest], random_state=seed)
    return tr, va, te


def shift_split(X, y, feature, seed, pool_fraction=0.6):
    """Covariate shift on real data: the test set is the 40% of cases with the largest value
    of `feature`; train and validation come from the remaining 60% (stratified 75/25).
    The shift is constructed by us, but the cases themselves are real."""
    order = np.argsort(X[feature].values, kind="stable")
    n_pool = int(pool_fraction * len(y))
    pool, te = order[:n_pool], order[n_pool:]
    tr, va = train_test_split(pool, test_size=0.25, stratify=y.values[pool], random_state=seed)
    return tr, va, te
