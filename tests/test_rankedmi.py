"""Small checks of the rankedmi package against the manuscript's constructed example and exact identities."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import rankedmi as rmi

DATA = Path(__file__).resolve().parents[1]/'data/illustration'


def test_reproduces_constructed_example():
    arrays = np.load(DATA/'cloud_100.npz')
    table = pd.read_csv(DATA/'illustration_profiles.csv.gz')
    for family in 'AB':
        p = rmi.profile(arrays['coordinates'], arrays['baseline_'+family])
        expected = np.sort(table[table.family.eq(family)].I.to_numpy())[::-1]
        assert p.K == 10 and p.n_cells == 1200
        np.testing.assert_allclose(p.values, expected, atol=1e-12)


def test_moran_equals_h_minus_g():
    rng = np.random.default_rng(0)
    xy = rng.random((400, 2)); labels = rng.integers(0, 4, 400)
    w = rmi.knn_graph(xy, k=10)
    codes, values, counts, n = rmi.autocorrelation(w, labels)
    f = np.asarray((w@(labels[:, None] == codes[None, :]).astype(float)))
    for a, v in zip(codes, values):
        inside = labels == a
        assert np.isclose(v, f[inside, a].mean()-f[~inside, a].mean())


def test_exact_w2_and_decomposition():
    a, b = np.array([.9, .4, .1]), np.array([.7, .5, .3, .2, 0.])
    t = (np.arange(600000)+.5)/600000                       # brute-force quadrature on a fine grid
    qa, qb = np.sort(a)[np.minimum((t*3).astype(int), 2)], np.sort(b)[np.minimum((t*5).astype(int), 4)]
    assert np.isclose(rmi.distance(a, b), np.sqrt(np.mean((qa-qb)**2)), atol=1e-6)
    full, centered = rmi.distance(a, b), rmi.distance(a, b, 'centered')
    assert np.isclose(full**2, (a.mean()-b.mean())**2+centered**2)
    assert np.isclose(rmi.distance(a, a+.3, 'centered'), 0) and np.isclose(rmi.distance(a, 2*a, 'standardized'), 0)
    d = rmi.distance_matrix([a, b, a+.1])
    assert np.allclose(d, d.T) and np.isclose(d[0, 1], full) and np.isclose(d[0, 2], .1)


def test_concentration_is_shift_invariant():
    v = np.array([.8, .5, .3, .2, .1, .05, 0, 0])
    assert np.isclose(rmi.concentration(v), rmi.concentration(v+.2))
    assert np.isclose(rmi.concentration(v), (.8+.5)/2-(.3+.2+.1+.05)/4)


def test_group_test():
    rng = np.random.default_rng(1)
    base = [np.sort(rng.random(rng.integers(6, 12))) for _ in range(20)]
    shifted = [v**3 for v in base[10:]]                      # different shape, not only a shift
    same = rmi.group_test(base, [0]*10+[1]*10, permutations=199)
    diff = rmi.group_test(base[:10]+shifted, [0]*10+[1]*10, permutations=199)
    assert diff.pvalue <= .01 < same.pvalue
    strat = rmi.group_test(base[:10]+shifted, [0]*10+[1]*10, permutations=199, strata=[0, 1]*10)
    assert strat.pvalue <= .01


def test_radius_graph_geary_and_anndata():
    rng = np.random.default_rng(2)
    xy = rng.random((500, 2)); labels = np.where(xy[:, 0] < .5, 'left', 'right')
    labels[rng.random(500) < .2] = 'mixed'
    p = rmi.profile(xy, labels, radius=.08)
    g = rmi.profile(xy, labels, statistic='geary')
    assert p.populations[-1] == 'mixed' and p.values[0] > .5 and g.values[0] > .5

    class Toy:                                               # duck-typed AnnData
        n_obs = 500
        obs = {'cell_type': labels, 'sample': np.repeat(['s1', 's2'], 250)}
        obsm = {'spatial': xy}
    profiles = rmi.from_anndata(Toy(), 'cell_type', sample_key='sample')
    assert set(profiles) == {'s1', 's2'} and all(q.K == 3 for q in profiles.values())
    with pytest.raises(ValueError):
        rmi.profile(xy, np.zeros(500))
