"""Exact 2-Wasserstein distances between ranked profiles, barycenters, concentration and a group test."""
from dataclasses import dataclass
import numpy as np

MODES = ('full', 'centered', 'standardized')


def _values(p):
    return np.asarray(getattr(p, 'values', p), float)


def transform(values, mode='full'):
    """Full values, values minus their mean, or values standardized to mean 0 and SD 1."""
    v = np.asarray(values, float)
    if mode == 'full':
        return v
    c = v-v.mean()
    if mode == 'centered':
        return c
    if mode == 'standardized':
        s = v.std()
        return c/s if s > 1e-12 else np.zeros_like(c)
    raise ValueError(f'mode must be one of {MODES}')


def _grid(sizes):
    """Union of the breakpoints j/K of all profiles, and the cell midpoints and widths of the union grid."""
    knots = np.unique(np.round(np.concatenate([np.arange(K+1)/K for K in set(sizes)]), 12))
    return (knots[1:]+knots[:-1])/2, np.diff(knots)


def _on_grid(values, mid):
    """Ascending quantile function of equally weighted values, evaluated at the grid midpoints."""
    v = np.sort(values)
    return v[np.minimum((mid*len(v)).astype(int), len(v)-1)]


def distance(a, b, mode='full'):
    """Exact W2 between two ranked profiles (or arrays of population values), for any numbers of populations."""
    va, vb = transform(_values(a), mode), transform(_values(b), mode)
    mid, width = _grid([len(va), len(vb)])
    return float(np.sqrt(np.sum(width*(_on_grid(va, mid)-_on_grid(vb, mid))**2)))


def quantile_matrix(profiles, mode='full'):
    """All profiles on their common exact grid: (matrix of quantile values, grid widths)."""
    values = [transform(_values(p), mode) for p in profiles]
    mid, width = _grid([len(v) for v in values])
    return np.stack([_on_grid(v, mid) for v in values]), width


def distance_matrix(profiles, mode='full'):
    """Symmetric matrix of exact W2 distances."""
    Q, width = quantile_matrix(profiles, mode)
    sq = np.sqrt(width)
    X = Q*sq
    gram = X@X.T
    norms = np.diag(gram)
    return np.sqrt(np.clip(norms[:, None]+norms[None, :]-2*gram, 0, None))


def barycenter(profiles, mode='full', weights=None):
    """Wasserstein barycenter: the average quantile function, returned as (breakpoints, values) in ascending order.

    For one-dimensional distributions the W2 barycenter is the pointwise average of the quantile functions.
    """
    Q, width = quantile_matrix(profiles, mode)
    w = np.ones(len(Q)) if weights is None else np.asarray(weights, float)
    return np.r_[0, np.cumsum(width)], (w/w.sum())@Q


def concentration(p):
    """Mean over the top quarter of ranks minus the mean over the middle half; unchanged by adding a constant."""
    v = np.sort(_values(p))[::-1]
    edges = np.arange(len(v)+1)/len(v)

    def segment(a, b):
        return float(np.sum(v*(np.clip(edges[1:], a, b)-np.clip(edges[:-1], a, b)))/(b-a))
    return segment(0, .25)-segment(.25, .75)


@dataclass
class GroupTestResult:
    statistic: float          # between-group dispersion sum_g n_g W2^2(barycenter_g, overall barycenter)
    pvalue: float
    barycenter_distance: float  # W2 between the two group barycenters (two groups only; otherwise nan)
    permutations: int
    groups: tuple


def group_test(profiles, groups, mode='centered', permutations=999, strata=None, seed=0):
    """Permutation test for a difference between groups of samples.

    The statistic is the between-group dispersion of the Wasserstein barycenters,
    T = sum_g n_g W2^2(barycenter_g, overall barycenter); for two groups it equals
    n_1 n_2 / n W2^2(barycenter_1, barycenter_2). Group labels are permuted, within ``strata`` when given
    (for example, position bins), and p = (1 + #{T_perm >= T_obs}) / (1 + permutations).
    """
    Q, width = quantile_matrix(profiles, mode)
    labels, y = np.unique(np.asarray(groups), return_inverse=True)
    if len(labels) < 2:
        raise ValueError('at least two groups are needed')
    X = Q*np.sqrt(width)
    centred = X-X.mean(axis=0)
    blocks = [np.arange(len(y))] if strata is None else [np.flatnonzero(np.asarray(strata) == s)
                                                         for s in np.unique(strata)]

    def statistic(lab):
        total = 0.
        for g in range(len(labels)):
            m = lab == g
            total += m.sum()*np.sum(centred[m].mean(axis=0)**2)
        return total
    observed = statistic(y)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        lab = y.copy()
        for b in blocks:
            lab[b] = rng.permutation(lab[b])
        exceed += statistic(lab) >= observed-1e-12
    gap = np.nan
    if len(labels) == 2:
        gap = float(np.sqrt(np.sum((X[y == 0].mean(axis=0)-X[y == 1].mean(axis=0))**2)))
    return GroupTestResult(float(observed), (1+exceed)/(1+permutations), gap, permutations, tuple(labels))
