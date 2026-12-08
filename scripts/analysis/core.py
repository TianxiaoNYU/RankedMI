"""Population-profile descriptors, fixed-count spatial controls and retrieval scoring."""
from pathlib import Path
import hashlib,os
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from .spatial import KNNMoran,w2_squared
LEVELS=['class','subclass','supertype','cluster']
METHODS=['profile','centered','standardized','mean_sd','mean','sd','ranked_abundance','type_count','geometry']
def seed(*parts):return int(hashlib.sha256('/'.join(map(str,parts)).encode()).hexdigest()[:16],16)
def entropy(labels, neighbors):
    """Entropy of each neighbor-label multiset, using runs of equal labels."""
    n, k = neighbors.shape
    ordered = np.sort(labels[neighbors], axis=1)
    starts = np.ones((n, k), bool)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    ids = np.flatnonzero(starts.ravel())
    sizes = np.diff(np.r_[ids, n*k])
    return np.log(k) - np.bincount(ids//k, weights=sizes*np.log(sizes), minlength=n)/k

def spatial_controls(labels, neighbors):
    n, k = neighbors.shape
    counts = np.bincount(labels)
    counts = counts[counts > 0]
    chance = np.sum(counts*(counts-1))/(n*(n-1))
    agreement = np.mean(labels[neighbors] == labels[:, None])
    m = np.arange(1, k+1)
    h0 = np.log(k) - np.sum(hypergeom.pmf(m[None, :], n, counts[:, None], k)*(m*np.log(m))[None, :])/k
    assert chance < 1 and h0 > 0
    h = entropy(labels, neighbors)
    # Collapse floating representations of the same finite occupancy partition.
    support, frequency = np.unique(np.round(h, 14), return_counts=True)
    metrics = dict(neighbor_agreement=(agreement-chance)/(1-chance),
                   entropy_deficit=1-h.mean()/h0, raw_agreement=agreement,
                   chance_agreement=chance, mean_entropy=h.mean(), chance_entropy=h0)
    return metrics, (support/h0, frequency/n)

def batch_w2_squared(a, b):
    """Exact W2 for batches of sorted equally weighted population profiles."""
    ka, kb = a.shape[1], b.shape[1]
    knots = np.unique(np.r_[np.arange(ka+1)/ka, np.arange(kb+1)/kb])
    mid = (knots[1:]+knots[:-1])/2
    ia = np.minimum((mid*ka).astype(int), ka-1)
    ib = np.minimum((mid*kb).astype(int), kb-1)
    return np.sum(np.diff(knots)[None, :]*(a[:, ia]-b[:, ib])**2, axis=1)

def score_matrix(ds, samples, repeat, direction, a, b, method, randomizations):
    """Distances have axes randomization, query sample, reference sample."""
    n = len(samples); idx = np.arange(n)
    self_d = ds[:, idx, idx]
    tied = np.isclose(ds, ds.min(axis=2, keepdims=True), atol=1e-12, rtol=1e-10)
    equal = np.isclose(ds, self_d[:, :, None], atol=1e-12, rtol=1e-10)
    other = ~np.eye(n, dtype=bool)[None, :, :]
    closer = (ds < self_d[:, :, None]) & ~equal & other
    farther = (ds > self_d[:, :, None]) & ~equal & other
    equals = (equal & other).sum(axis=2)
    shape = self_d.shape
    return pd.DataFrame(dict(randomization=np.repeat(randomizations, n), repeat=repeat,
        direction=direction, query_level=a, reference_level=b, method=method,
        sample=np.tile(samples, len(randomizations)),
        accuracy=(tied[:, idx, idx]/tied.sum(axis=2)).reshape(-1),
        pairwise_discrimination=((farther.sum(axis=2)+.5*equals)/(n-1)).reshape(-1),
        reciprocal_midrank=(1/(1+closer.sum(axis=2)+.5*equals)).reshape(-1),
        self_distance=self_d.reshape(-1)))

def make_half(labels, rng):
    mask = np.zeros(len(labels), dtype=bool)
    for a in np.unique(labels):
        ids = np.flatnonzero(labels == a)
        take = len(ids) // 2 + (int(rng.integers(2)) if len(ids) % 2 else 0)
        mask[rng.choice(ids, take, replace=False)] = True
    return mask

def representation(values, counts, radius):
    v = np.asarray(values, float)
    assert len(v) >= 2 and np.isfinite(v).all()
    centered = v-v.mean()
    return dict(profile=np.sort(v), centered=np.sort(centered),
                standardized=np.sort(centered/v.std()) if v.std() > 1e-12 else np.zeros(len(v)),
                mean_sd=np.array([v.mean(), v.std()]), mean=np.array([v.mean()]),
                sd=np.array([v.std()]), ranked_abundance=np.sort(np.asarray(counts, float)),
                type_count=np.array([len(v)]), geometry=np.array([radius]))

def distance(a, b, method):
    if method in ['profile', 'centered', 'standardized', 'ranked_abundance']:
        return float(np.sqrt(w2_squared(a[method], b[method])))
    return float(np.linalg.norm(a[method]-b[method]))
