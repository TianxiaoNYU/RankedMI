"""Spatial graphs, population-wise autocorrelation and ranked profiles."""
from dataclasses import dataclass, field
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

STATISTICS = ('moran', 'geary')


def knn_graph(xy, k=10, groups=None):
    """Row-standardized directed k-nearest-neighbour graph without self-edges.

    ``groups`` (optional) restricts neighbours to cells of the same group, for example the imaging field.
    """
    xy = np.asarray(xy, float)
    n = len(xy)
    groups = np.zeros(n, int) if groups is None else np.asarray(groups)
    neighbors = np.empty((n, k), np.int64)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        if len(ids) <= k:
            raise ValueError(f'group {g!r} has {len(ids)} cells; more than k={k} are needed')
        _, nn = cKDTree(xy[ids]).query(xy[ids], k=k+1)
        # drop each cell itself, wherever ties among equidistant cells placed it
        order = np.argsort(nn == np.arange(len(ids))[:, None], axis=1, kind='stable')[:, :k]
        neighbors[ids] = ids[np.take_along_axis(nn, order, axis=1)]
    return sparse.csr_matrix((np.full(n*k, 1/k), neighbors.ravel(), np.arange(0, n*k+1, k)), shape=(n, n))


def radius_graph(xy, radius):
    """Row-standardized graph linking cells closer than ``radius``; isolated cells have empty rows."""
    xy = np.asarray(xy, float)
    n = len(xy)
    pairs = cKDTree(xy).query_pairs(radius, output_type='ndarray')
    rows, cols = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    return row_standardize(sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)))


def row_standardize(adjacency):
    """Scale each row of a non-negative adjacency matrix to sum to one; empty rows stay empty."""
    a = sparse.csr_matrix(adjacency, dtype=float)
    a.setdiag(0)
    a.eliminate_zeros()
    total = np.asarray(a.sum(axis=1)).ravel()
    scale = np.divide(1., total, out=np.zeros_like(total), where=total > 0)
    return sparse.diags(scale)@a


def autocorrelation(weights, labels, statistic='moran'):
    """Moran's I (or 1 - Geary's C) of every population indicator on a row-standardized graph.

    Cells without neighbours are removed first. Returns (codes, values, counts, n) with one entry per population
    present among the remaining cells. With h the mean fraction of same-population neighbours of the population's
    cells and d its share of incoming weight, I = (h - d)/(1 - p) and C = (n - 1)/(2n) (p + d - 2ph)/(p(1 - p)).
    """
    if statistic not in STATISTICS:
        raise ValueError(f'statistic must be one of {STATISTICS}')
    w = sparse.csr_matrix(weights)
    labels = np.asarray(labels)
    connected = np.diff(w.indptr) > 0
    if not connected.all():
        idx = np.flatnonzero(connected)
        w, labels = w[idx][:, idx], labels[idx]
    codes, y = np.unique(labels, return_inverse=True)
    n, K = len(y), len(codes)
    x = sparse.csr_matrix((np.ones(n), (np.arange(n), y)), shape=(n, K))
    count = np.bincount(y, minlength=K).astype(float)
    p = count/n
    hom = np.asarray(x.multiply(w@x).sum(axis=0)).ravel()
    incoming = np.bincount(y, weights=np.asarray(w.sum(axis=0)).ravel(), minlength=K)/n
    with np.errstate(divide='ignore', invalid='ignore'):
        h = hom/count
        if statistic == 'moran':
            values = (h-incoming)/(1-p)
        else:
            values = 1-(n-1)/(2*n)*(p+incoming-2*p*h)/(p*(1-p))
    return codes, values, count.astype(int), n


@dataclass
class Profile:
    """Ranked profile of one sample: population values sorted in decreasing order, each with weight 1/K."""
    values: np.ndarray
    populations: np.ndarray
    counts: np.ndarray
    n_cells: int
    statistic: str = 'moran'
    meta: dict = field(default_factory=dict)

    @property
    def K(self):
        return len(self.values)

    @property
    def mean(self):
        return float(np.mean(self.values))

    @property
    def sd(self):
        return float(np.std(self.values))

    def quantile(self, t):
        """Value at fractional rank t in [0, 1), counted from the most segregated population."""
        t = np.asarray(t, float)
        return self.values[np.minimum((t*self.K).astype(int), self.K-1)]

    def to_frame(self):
        import pandas as pd
        return pd.DataFrame({'rank': np.arange(1, self.K+1), 'population': self.populations, 'value': self.values,
                             'cells': self.counts})


def profile(xy=None, labels=None, k=10, min_cells=10, statistic='moran', graph=None, radius=None, groups=None,
            meta=None):
    """Ranked profile of one sample.

    The graph is, in order of precedence, ``graph`` (any adjacency or weight matrix, row-standardized here),
    a fixed-radius graph when ``radius`` is given, or the k-nearest-neighbour graph of ``xy``. Populations with at
    least ``min_cells`` cells that do not make up the whole sample are eligible.
    """
    if labels is None:
        raise ValueError('labels are required')
    if graph is not None:
        w = row_standardize(graph)
    elif radius is not None:
        w = radius_graph(xy, radius)
    else:
        w = knn_graph(xy, k=k, groups=groups)
    codes, values, counts, n = autocorrelation(w, labels, statistic)
    eligible = (counts >= min_cells) & (counts < n)
    if eligible.sum() < 2:
        raise ValueError('fewer than two eligible populations')
    order = np.argsort(-values[eligible], kind='stable')
    return Profile(values=values[eligible][order], populations=codes[eligible][order], counts=counts[eligible][order],
                   n_cells=int(n), statistic=statistic, meta=dict(meta or {}))
