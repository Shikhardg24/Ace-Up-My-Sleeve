"""
K-Means card abstraction.

Given per-hand equity features (E[HS], E[HS^2]) we cluster the 169 pre-flop
hands into K buckets. The solver then treats every hand in a bucket as
identical, shrinking the strategic decision space from 169 hands to K. This is a
*lossy* abstraction (unlike Leduc's lossless suit-isomorphism): we deliberately
trade a little strategic precision for a massive reduction in game size, the
core technique behind every large-scale poker bot (Cepheus, Libratus, Pluribus).

We standardise features before clustering so E[HS] and E[HS^2] contribute on a
comparable scale, then use scikit-learn's K-Means.
"""
from __future__ import annotations

from typing import List, Dict
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .equity import HandFeature


def bucket_hands(feats: List[HandFeature], k: int = 8, seed: int = 0):
    """Cluster hands into k buckets on (E[HS], E[HS^2]). 

    Returns (labels, model, scaler, X) where labels[i] is the bucket of
    feats[i]. Bucket ids are renumbered so that 0 is the weakest bucket
    (lowest mean E[HS]) and k-1 the strongest -- handy for interpretation.
    """
    X = np.array([[f.e_hs, f.e_hs2] for f in feats])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    raw = km.fit_predict(Xs)

    # reorder clusters by mean equity (weak -> strong)
    order = sorted(range(k), key=lambda c: X[raw == c, 0].mean())
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[c] for c in raw])
    return labels, km, scaler, X


def bucket_table(feats: List[HandFeature], labels: np.ndarray) -> Dict[int, list]:
    """Return {bucket_id: [hand labels...]} sorted by equity inside each."""
    table: Dict[int, list] = {}
    for f, b in zip(feats, labels):
        table.setdefault(int(b), []).append((f.label, f.e_hs))
    for b in table:
        table[b].sort(key=lambda x: -x[1])
        table[b] = [lbl for lbl, _ in table[b]]
    return dict(sorted(table.items()))


def inertia_curve(feats: List[HandFeature], ks: List[int], seed: int = 0):
    """K-Means inertia for several k (the 'elbow' diagnostic)."""
    X = np.array([[f.e_hs, f.e_hs2] for f in feats])
    Xs = StandardScaler().fit_transform(X)
    out = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        out.append((k, float(km.inertia_)))
    return out
