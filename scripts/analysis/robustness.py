"""Robustness of the class-level ABCA-1 profiles behind Fig. 2.

Every perturbation recomputes all 147 profiles from cell coordinates and class labels:
cell subsampling, label noise, a fixed-radius graph in place of the 10-nearest-neighbour graph, and Geary's C in
place of Moran's I. Each is scored against the unperturbed profiles by self-matching, by the rank concordance of
the 10,731 between-section distances, by re-running the four-band AP segmentation, and by the concentration of
segregation.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from .spatial import KNNMoran
from .brain import read_col
from .core import seed
from .evaluate import bank, matrices
from .segmentation import segment_profiles, boundaries
from .generalization import concentration

K = 10
MIN_CELLS = 10
FRACTIONS = [.75, .5, .25]
NOISE = [.05, .1, .2]
REPLICATES = 3
RADIUS_MM = None  # set in compute(): median 10th-neighbour distance over all ABCA-1 cells


def knn_weights(neighbors):
    n, k = neighbors.shape
    return sparse.csr_matrix((np.full(n*k, 1/k), neighbors.ravel(), np.arange(0, n*k+1, k)), shape=(n, n))


def radius_weights(xy, radius):
    """Row-standardized fixed-radius graph without self-loops; returns weights and the non-isolated cells."""
    pairs = cKDTree(xy).query_pairs(radius, output_type='ndarray')
    n = len(xy)
    a = sparse.coo_matrix((np.ones(2*len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                          shape=(n, n)).tocsr()
    keep = np.flatnonzero(np.diff(a.indptr) > 0)
    a = a[keep][:, keep]
    degree = np.diff(a.indptr)
    return sparse.diags(1/degree)@a, keep, degree


def autocorrelation(w, labels, n_types):
    """Moran's I and Geary's C of every population indicator on a row-standardized graph.

    With h the mean fraction of same-population neighbours and d the in-weight share of the population,
    I = (h - d)/(1 - p) and C = (n - 1)/(2n) (p + d - 2ph)/(p(1 - p)).
    """
    n = w.shape[0]
    x = sparse.csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, n_types))
    count = np.bincount(labels, minlength=n_types).astype(float)
    p = count/n
    hom = np.asarray(x.multiply(w@x).sum(axis=0)).ravel()
    indegree = np.asarray(w.sum(axis=0)).ravel()
    d = np.bincount(labels, weights=indegree, minlength=n_types)/n
    with np.errstate(divide='ignore', invalid='ignore'):
        h = hom/count
        moran = (h-d)/(1-p)
        geary = (n-1)/(2*n)*(p+d-2*p*h)/(p*(1-p))
    return moran, geary, count


def profile(values, count, n):
    eligible = (count >= MIN_CELLS) & (count < n)
    v = np.sort(values[eligible])
    assert len(v) >= 2 and np.isfinite(v).all()
    return v


def section_task(path_string, radius):
    path = Path(path_string)
    name = 'Zhuang-'+path.stem
    with h5py.File(path) as h:
        xy = h['axis_xy_mm'][:]
        classes, labels = np.unique(read_col(h, 'class'), return_inverse=True)
    n, types = len(labels), len(classes)
    out = {}
    graph = KNNMoran(xy, k=K)
    w = knn_weights(graph.neighbors)
    moran, geary, count = autocorrelation(w, labels, types)
    present = count > 0
    assert np.allclose(moran[present], graph(labels, types)[present], atol=1e-12)
    out['reference', 0] = profile(moran, count, n)
    out['geary', 0] = profile(1-geary, count, n)
    for fraction in FRACTIONS:
        for r in range(REPLICATES):
            rng = np.random.default_rng(seed('robustness-subsample-v1', name, fraction, r))
            keep = np.sort(rng.choice(n, int(round(fraction*n)), replace=False))
            lab = labels[keep]
            v = KNNMoran(xy[keep], k=K)(lab, types)
            out[f'subsample_{fraction:g}', r] = profile(v, np.bincount(lab, minlength=types), len(lab))
    frequencies = count/n
    for rate in NOISE:
        for r in range(REPLICATES):
            rng = np.random.default_rng(seed('robustness-noise-v1', name, rate, r))
            lab = labels.copy()
            flip = np.flatnonzero(rng.random(n) < rate)
            lab[flip] = rng.choice(types, len(flip), p=frequencies)
            v, _, c = autocorrelation(w, lab, types)
            out[f'noise_{rate:g}', r] = profile(v, c, n)
    wr, keep, degree = radius_weights(xy, radius)
    v, _, c = autocorrelation(wr, labels[keep], types)
    out['radius', 0] = profile(v, c, len(keep))
    info = dict(section=name, n_cells=n, radius_isolated=int(n-len(keep)), radius_median_degree=float(np.median(degree)),
                knn_median_kth_mm=float(np.median(graph.kth_distance)))
    return name, out, info


def distances(profiles, references=None, mode=0):
    """Exact W2 between ascending profiles: mode 0 full, 1 centred, 2 standardized."""
    a = bank([p[None, :] for p in profiles])
    b = a if references is None else bank([p[None, :] for p in references])
    d = matrices(a, b)[mode, 0]
    if references is None:
        np.fill_diagonal(d, 0)
    return d


def self_match(query, reference, z, mode=0, within_mm=.25):
    """Credit for the nearest reference being the query's own section (ties split), or lying within 0.25 mm."""
    d = distances(query, reference, mode)
    best = np.isclose(d, d.min(axis=1, keepdims=True), rtol=1e-10, atol=1e-12)
    weight = best/best.sum(axis=1, keepdims=True)
    own = float(np.mean(np.diag(weight)))
    near = float(np.mean(np.sum(weight*(np.abs(z[:, None]-z[None, :]) <= within_mm+1e-9), axis=1)))
    return own, near


def compute(data_dir, output, reference_dir, workers=2):
    out = Path(output)/'robustness'
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((Path(data_dir)/'brain').glob('*.h5'))
    assert len(files) == 147
    regions = pd.read_csv(Path(reference_dir)/'axis/ap_regions.csv.gz')
    sections = pd.read_csv(Path(reference_dir)/'axis/sections.csv.gz').query('k==10 and min_cells==10')
    radius = float(np.median(sections.median_neighbor_distance))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(section_task, map(str, files), [radius]*len(files)))
    by_name = {name: (prof, info) for name, prof, info in results}
    order = regions.sort_values(['z', 'section']).section.tolist()
    z = regions.set_index('section').loc[order, 'z'].to_numpy()
    meta = regions.set_index('section').loc[order].reset_index()
    # Equidistant neighbours can be ordered differently by other SciPy versions; differences stay below 1e-3.
    stored = np.load(Path(reference_dir)/'axis/profiles.npz')
    deviation = max(float(np.max(np.abs(by_name[s][0]['reference', 0]-stored[s][::-1]))) for s in order)
    assert deviation < 1e-3, deviation
    reference = [by_name[s][0]['reference', 0] for s in order]
    ref_full, ref_centered = distances(reference), distances(reference, mode=1)
    tri = np.triu_indices(len(order), 1)
    ref_labels, _ = segment_profiles(ref_centered)
    ref_cuts = np.array(boundaries(meta, ref_labels))
    ref_conc = np.array([concentration(p) for p in reference])
    keys = sorted({k for name in order for k in by_name[name][0]} - {('reference', 0)},
                  key=lambda k: (k[0].split('_')[0], k[0], k[1]))
    rows, cut_rows = [], []
    for kind, replicate in keys:
        prof = [by_name[s][0][kind, replicate] for s in order]
        full, centered = distances(prof), distances(prof, mode=1)
        labels, _ = segment_profiles(centered)
        cuts = np.array(boundaries(meta, labels))
        row = dict(perturbation=kind, replicate=replicate,
                   distance_spearman_full=float(spearmanr(full[tri], ref_full[tri])[0]),
                   distance_spearman_centered=float(spearmanr(centered[tri], ref_centered[tri])[0]),
                   max_boundary_shift_mm=float(np.max(np.abs(cuts-ref_cuts))),
                   same_region=float(np.mean(labels == ref_labels)),
                   concentration_pearson=float(np.corrcoef([concentration(p) for p in prof], ref_conc)[0, 1]),
                   median_K=float(np.median([len(p) for p in prof])))
        for mode, label in [(0, 'full'), (2, 'standardized')]:
            own, near = self_match(prof, reference, z, mode)
            row[f'self_match_{label}'], row[f'match_within_0p25mm_{label}'] = own, near
        row['mean_ratio'] = float(np.median([p.mean()/q.mean() for p, q in zip(prof, reference)]))
        row['sd_ratio'] = float(np.median([p.std()/q.std() for p, q in zip(prof, reference)]))
        rows.append(row)
        cut_rows += [dict(perturbation=kind, replicate=replicate, boundary=i+1, mm=float(c)) for i, c in enumerate(cuts)]
        print(kind, replicate, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    cut_rows += [dict(perturbation='reference', replicate=0, boundary=i+1, mm=float(c)) for i, c in enumerate(ref_cuts)]
    table = pd.DataFrame(rows)
    table.to_csv(out/'robustness_replicates.csv.gz', index=False)
    pd.DataFrame(cut_rows).to_csv(out/'robustness_boundaries.csv.gz', index=False)
    info = pd.DataFrame([by_name[s][1] for s in order])
    info.to_csv(out/'robustness_sections.csv.gz', index=False)
    np.savez_compressed(out/'robustness_profiles.npz', **{f'{s}__{k}__{r}': p for s in order
                                                          for (k, r), p in by_name[s][0].items()})
    record = dict(sections=len(order), k=K, min_cells=MIN_CELLS, fractions=FRACTIONS, label_noise=NOISE,
                  replicates=REPLICATES, radius_mm=radius, reference_boundaries_mm=ref_cuts.tolist(),
                  radius_isolated_cells=int(info.radius_isolated.sum()), cells=int(info.n_cells.sum()),
                  radius_median_degree=float(info.radius_median_degree.median()),
                  max_deviation_from_stored_profiles=deviation)
    (out/'robustness_record.json').write_text(json.dumps(record, indent=2)+'\n')
    return table
